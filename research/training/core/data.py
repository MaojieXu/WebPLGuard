"""Read training windows, select validation groups and construct batches."""
from collections import Counter
import json
import random

from webplguard.windowing import MODEL, REVISION, MAX_WINDOW_TOKENS

COLUMNS = ["group_id", "entry_id", "split", "input_ids", "input_tokens", "fragments"]

def read_window_summary(data):
    summary = json.loads((data / "summary.json").read_text(encoding="utf-8"))
    if (summary.get("complete") is not True or summary.get("tokenizer") != MODEL
            or summary.get("tokenizer_revision") != REVISION
            or not 0 < summary["max_tokens"] <= MAX_WINDOW_TOKENS):
        raise ValueError("Expected complete windows prepared with the pinned EdgeCoder tokenizer")
    return {key: summary[key] for key in ("complete", "tokenizer", "tokenizer_revision", "mask_token_id",
                                          "max_tokens", "fragment_tokens", "overlap_tokens", "splits")}


def validation_groups(source, fraction, seed):
    counts = Counter()
    for batch in source.iter_batches(columns=["group_id"]):
        counts.update(batch.column(0).to_pylist())
    if len(counts) < 2 or None in counts or "" in counts:
        raise ValueError("Training Parquet needs at least two distinct, nonempty group IDs")
    groups = sorted(counts)
    random.Random(seed).shuffle(groups)
    total = source.metadata.num_rows
    target = min(total - 1, max(1, round(total * fraction)))
    selected = set()
    count = 0
    for group in groups:
        if count + counts[group] <= target:
            selected.add(group)
            count += counts[group]
    if not selected:
        selected.add(min(groups, key=counts.__getitem__))
    return selected


def windows(source, groups, *, validation, seed):
    row_groups = list(range(source.num_row_groups))
    rng = random.Random(seed)
    if not validation:
        rng.shuffle(row_groups)
    for index in row_groups:
        table = source.read_row_group(index, columns=COLUMNS)
        keep = [(group in groups) == validation for group in table["group_id"].to_pylist()]
        rows = table.filter(keep).to_pylist()
        if not validation:
            rng.shuffle(rows)
        for row in rows:
            if row["split"] != "train":
                raise ValueError("Expected only train rows in train.parquet")
            parts = [part for part in row["fragments"] if part["use_for_loss"]]
            if parts:
                row["fragments"] = parts
                yield row


def collate(rows, pad_id, mask_id, max_tokens, torch):
    width = max(row["input_tokens"] for row in rows)
    if not 0 < width <= max_tokens:
        raise ValueError(f"Invalid batch sequence length: {width}")
    ids = torch.full((len(rows), width), pad_id, dtype=torch.long)
    attention = torch.zeros_like(ids)
    labels = torch.full_like(ids, -100)
    for index, row in enumerate(rows):
        tokens = row["input_ids"]
        size = row["input_tokens"]
        if len(tokens) != size or not 0 < size <= width:
            raise ValueError("Stored input length does not match token IDs")
        positions, values = [], []
        for part in row["fragments"]:
            pos, label = part["mask_position"], part["label"]
            if not 0 <= pos < size or tokens[pos] != mask_id or label not in (0, 1) or part["overlap"]:
                raise ValueError("Invalid supervised mask position or label")
            positions.append(pos)
            values.append(label)
        if len(positions) != len(set(positions)):
            raise ValueError("Duplicate supervised mask position")
        ids[index, :size] = torch.tensor(tokens)
        attention[index, :size] = 1
        labels[index, positions] = torch.tensor(values)
    return {"input_ids": ids.cuda(), "attention_mask": attention.cuda(), "labels": labels.cuda()}
