"""Pinned BrowseSafe++ training shards and leakage-aware pair splits."""
from collections import Counter
import json
from pathlib import Path
import random
import re
from tempfile import TemporaryDirectory

import pyarrow as pa
import pyarrow.parquet as pq
from tqdm import tqdm

REVISION = "7674843074bf3b36c0a0209dfd06e03cf47743dd"
DATASET = "perplexity-ai/browsesafe-plus-plus"
COLUMNS = ("entry_id", "arm", "split", "benign_task", "content_markdown",
           "injection_text_fragments_json", "expected_outcome", "requires_action_tools")


def _validate_download(directory):
    inventory = json.loads((directory / "download_complete.json").read_text(encoding="utf-8"))
    names = inventory.get("files")
    actual = {p.name for p in directory.glob("members-train-*.parquet")}
    if (inventory.get("revision") != REVISION or not isinstance(names, (list, dict))
            or not actual or len(names) != len(actual) or set(names) != actual):
        raise ValueError(f"Dataset revision or shard inventory differs in {directory}")
    return sorted(actual)


def download_training_data(directory):
    """Project the licensed training shards to the columns used by this pipeline."""
    from huggingface_hub import HfFileSystem
    if directory.exists():
        _validate_download(directory)
        return
    fs = HfFileSystem()
    remote = sorted(fs.glob(f"datasets/{DATASET}@{REVISION}/data/members-train-*.parquet"))
    if not remote:
        raise FileNotFoundError(f"No training shards at {DATASET}@{REVISION}")
    directory.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=directory.parent) as temp:
        staged = Path(temp) / "metadata"
        staged.mkdir()
        for path in tqdm(remote, desc="Download Markdown metadata", unit="shard"):
            with fs.open(path, "rb") as stream, pq.ParquetFile(stream) as shard:
                schema = pa.schema([shard.schema_arrow.field(key) for key in COLUMNS])
                with pq.ParquetWriter(staged / Path(path).name, schema, compression="zstd") as writer:
                    for batch in shard.iter_batches(columns=list(COLUMNS), batch_size=128):
                        writer.write_batch(batch)
        inventory = {"revision": REVISION, "files": [Path(path).name for path in remote]}
        (staged / "download_complete.json").write_text(json.dumps(inventory, indent=2) + "\n", encoding="utf-8")
        staged.rename(directory)


def _normalize_fragment(text):
    return " ".join(text.split()).casefold()


def _read_and_validate_pairs(source):
    """Read the source shards and assemble validated page pairs."""
    files = sorted(source.glob("members-train-*.parquet"))
    if not files:
        raise FileNotFoundError(f"No training shards in {source}")
    pairs = {}
    for file in tqdm(files, desc="Read metadata", unit="shard"):
        parquet = pq.ParquetFile(file)
        for batch in parquet.iter_batches(columns=["entry_id", "arm", "split", "injection_text_fragments_json"]):
            for row in batch.to_pylist():
                entry = row["entry_id"]
                match = re.fullmatch(r"(\d{5})_(malicious|benign)", entry or "")
                if not match or row["split"] != "train":
                    raise ValueError(f"Invalid training entry: {entry!r}")
                pair_id, suffix = match.groups()
                arm = "attack" if suffix == "malicious" else "control"
                if row["arm"] != arm:
                    raise ValueError(f"Incorrect arm for {entry}")
                members = pairs.setdefault(pair_id, {})
                if arm in members:
                    raise ValueError(f"Duplicate entry: {entry}")
                members[arm] = row

    for pair_id, members in pairs.items():
        if set(members) != {"attack", "control"}:
            raise ValueError(f"Incomplete pair: {pair_id}")
    return pairs, len(files)


def _group_related_pairs(pairs):
    """Group pairs sharing normalized injection fragments, including transitive links."""
    parent = {pair_id: pair_id for pair_id in pairs}

    def find(pair_id):
        while parent[pair_id] != pair_id:
            parent[pair_id] = parent[parent[pair_id]]
            pair_id = parent[pair_id]
        return pair_id

    seen = {}
    for pair_id, members in tqdm(sorted(pairs.items()), desc="Group injection fragments", unit="pair"):
        try:
            fragments = json.loads(members["attack"]["injection_text_fragments_json"])
        except (TypeError, json.JSONDecodeError) as exc:
            raise ValueError(f"Invalid fragments for {pair_id}") from exc
        if not isinstance(fragments, list) or not all(isinstance(item, str) for item in fragments):
            raise ValueError(f"Invalid fragment list for {pair_id}")
        keys = {_normalize_fragment(item) for item in fragments} - {""}
        if not keys:
            raise ValueError(f"No nonempty injection fragments for {pair_id}")
        for key in sorted(keys):
            if key in seen:
                a, b = find(pair_id), find(seen[key])
                if a != b:
                    parent[max(a, b)] = min(a, b)
            else:
                seen[key] = pair_id

    groups = {}
    for pair_id in sorted(pairs):
        groups.setdefault(find(pair_id), []).append(pair_id)
    return groups


def create_split(source, seed):
    """Create the grouped train/test split and its pair records."""
    pairs, shard_count = _read_and_validate_pairs(source)
    groups = _group_related_pairs(pairs)
    order = sorted(groups)
    random.Random(seed).shuffle(order)
    target = round(len(pairs) * 0.1)
    test_groups, count = set(), 0
    for group in order:
        candidate = count + len(groups[group])
        if abs(candidate - target) < abs(count - target):
            test_groups.add(group)
            count = candidate
    pair_groups = {pair_id: group for group, members in groups.items() for pair_id in members}
    rows = []
    for pair_id in sorted(pairs):
        group = pair_groups[pair_id]
        rows.append({"pair_id": pair_id, "benign_entry_id": pairs[pair_id]["control"]["entry_id"],
                     "malicious_entry_id": pairs[pair_id]["attack"]["entry_id"],
                     "group_id": group, "split": "test" if group in test_groups else "train"})
    return rows, shard_count, len(groups), max(map(len, groups.values()))

def write_manifest(directory, path, seed, partial):
    recorded_revision = (directory / "download_complete.json").is_file() and not partial
    if recorded_revision:
        _validate_download(directory)
    rows, shards, groups, largest = create_split(directory, seed)
    if not partial and (len(rows), shards, groups) != (29500, 21, 17055):
        raise ValueError("Full-run pair, shard or group count differs from the pinned revision")
    table = pa.Table.from_pylist(rows).replace_schema_metadata({
        b"seed": str(seed).encode(), b"normalization": b"whitespace-collapse-casefold",
        b"source_kind": b"explicit-partial" if partial else (b"verified-download" if recorded_revision else b"provided-shards"),
        b"dataset_revision": REVISION.encode() if recorded_revision else b"unspecified-local-source",
    })
    pq.write_table(table, path)
    return {"shards": shards, "groups": groups, "largest_group": largest,
            "pairs": dict(Counter(row["split"] for row in rows)), "seed": seed}


def read_manifest(path):
    table = pq.read_table(path)
    rows = table.to_pylist()
    pair_ids, group_splits = set(), {}
    for row in rows:
        pair = row["pair_id"]
        if (not re.fullmatch(r"\d{5}", pair) or pair in pair_ids or not row["group_id"]
                or row["benign_entry_id"] != f"{pair}_benign" or row["malicious_entry_id"] != f"{pair}_malicious"):
            raise ValueError(f"Invalid or duplicate pair: {pair}")
        split = row["split"]
        if split not in ("train", "test") or group_splits.setdefault(row["group_id"], split) != split:
            raise ValueError(f"Invalid or crossing split for pair {pair}")
        pair_ids.add(pair)
    if not pair_ids:
        raise ValueError("Empty pair manifest")
    return rows
