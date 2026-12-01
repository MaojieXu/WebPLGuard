"""Fine-tune EdgeCoder with FlashDeBERTa on prepared Markdown windows."""

import argparse
from collections import Counter
from importlib.metadata import version
from itertools import islice
import json
import math
from pathlib import Path
import random
from tempfile import TemporaryDirectory

from .model import CUDA_CACHE_CLEAR_INTERVAL, clear_training_cuda_cache, load_edgecoder, read_window_summary

COLUMNS = ["group_id", "entry_id", "split", "input_ids", "input_tokens", "fragments"]


def read_config(path):
    config = json.loads(path.read_text(encoding="utf-8"))
    integers = ("batch_size", "gradient_accumulation_steps", "epochs", "checkpoint_every_steps")
    for key in integers:
        if type(config.get(key)) is not int or config[key] < 1:
            raise ValueError(f"{key} must be a positive integer")
    if type(config.get("seed")) is not int or not 0 <= config["seed"] < 2**32:
        raise ValueError("seed must be an integer in [0, 2**32)")
    for key in ("learning_rate", "weight_decay", "validation_fraction"):
        value = config.get(key)
        if type(value) not in (int, float) or not math.isfinite(value):
            raise ValueError(f"{key} must be a finite number")
    if config["learning_rate"] <= 0 or config["weight_decay"] < 0:
        raise ValueError("learning_rate must be positive and weight_decay must be nonnegative")
    if not 0 < config["validation_fraction"] < 1:
        raise ValueError("validation_fraction must be in (0, 1)")
    return config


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


def supervised_fragments(row):
    return [part for part in row["fragments"] if part["use_for_loss"]]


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
            parts = supervised_fragments(row)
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


def train_step(model, optimizer, rows, batch_size, make_batch, torch):
    model.train()
    torch.cuda.reset_peak_memory_stats()
    count = sum(len(row["fragments"]) for row in rows)
    loss_sum = torch.zeros((), device="cuda")
    for start in range(0, len(rows), batch_size):
        chunk = rows[start:start + batch_size]
        batch = make_batch(chunk)
        units = sum(len(row["fragments"]) for row in chunk)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            loss = model(**batch).loss * (units / count)
        loss.backward()
        loss_sum += loss.detach()
        del batch, loss
    grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
    if not torch.isfinite(loss_sum):
        raise RuntimeError("Training loss is not finite")
    optimizer.step()
    optimizer.zero_grad(set_to_none=True)
    return {
        "loss": loss_sum.item(), "grad_norm": grad_norm.item(), "windows": len(rows),
        "microbatches": math.ceil(len(rows) / batch_size), "supervised_masks": count,
        "cuda_allocated_mib": round(torch.cuda.memory_allocated() / 2**20, 1),
        "cuda_reserved_mib": round(torch.cuda.memory_reserved() / 2**20, 1),
        "cuda_peak_allocated_mib": round(torch.cuda.max_memory_allocated() / 2**20, 1),
        "cuda_peak_reserved_mib": round(torch.cuda.max_memory_reserved() / 2**20, 1),
    }


def evaluate(model, rows, batch_size, make_batch, torch):
    model.eval()
    lines = {}
    loss_sum = 0.0
    masks = used_windows = 0
    with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
        while chunk := list(islice(rows, batch_size)):
            batch = make_batch(chunk)
            output = model(**batch)
            supervised = batch["labels"] != -100
            scores = iter(output.logits[supervised].float().softmax(-1)[:, 1].tolist())
            units = sum(len(row["fragments"]) for row in chunk)
            masks += units
            used_windows += len(chunk)
            loss_sum += output.loss.item() * units
            for row in chunk:
                for part in sorted(row["fragments"], key=lambda part: part["mask_position"]):
                    key = (row["entry_id"], part["original_line_id"])
                    score, label = lines.get(key, (0.0, 0))
                    lines[key] = (max(score, next(scores)), max(label, part["label"]))
            del output, batch, supervised
            if used_windows % (batch_size * CUDA_CACHE_CLEAR_INTERVAL) == 0:
                clear_training_cuda_cache(torch)
    if not masks or not math.isfinite(loss_sum):
        raise RuntimeError("Evaluation produced no usable loss")
    tp = sum(label == 1 and score >= 0.5 for score, label in lines.values())
    fp = sum(label == 0 and score >= 0.5 for score, label in lines.values())
    fn = sum(label == 1 and score < 0.5 for score, label in lines.values())
    return {
        "loss": loss_sum / masks, "windows": used_windows, "supervised_masks": masks, "lines": len(lines),
        "threshold": 0.5, "tp": tp, "fp": fp, "fn": fn,
        "precision": tp / max(1, tp + fp), "recall": tp / max(1, tp + fn),
        "f1": (2 * tp) / max(1, 2 * tp + fp + fn),
    }


def save_checkpoint(output, model, tokenizer, optimizer, identity, cursor, torch):
    step = cursor["optimizer_steps"]
    target = output / f"checkpoint-{step:08d}"
    with TemporaryDirectory(prefix=".checkpoint-", dir=output) as temp:
        stage = Path(temp) / "model"
        model.save_pretrained(stage)
        tokenizer.save_pretrained(stage)
        state = dict(identity=identity, cursor=cursor, optimizer=optimizer.state_dict(),
                     cpu_rng=torch.get_rng_state(), cuda_rng=torch.cuda.get_rng_state())
        torch.save(state, stage / "training_state.pt")
        stage.rename(target)
    return target


def log_event(path, event):
    with path.open("a", encoding="utf-8") as out:
        out.write(json.dumps(event, allow_nan=False) + "\n")


def run(args):
    import pyarrow.parquet as pq
    import torch
    from tqdm import tqdm

    config = read_config(args.config)
    summary = read_window_summary(args.data)
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise RuntimeError("Training requires a CUDA GPU with BF16 support")
    train_path = args.data / "train.parquet"
    with pq.ParquetFile(train_path) as source:
        if source.metadata.num_rows != summary["splits"]["train"]["windows"]:
            raise ValueError("Training Parquet count differs from its summary")
        groups = validation_groups(source, config["validation_fraction"], config["seed"])
        identity = dict(config=config, train_size=train_path.stat().st_size,
                        row_group_sizes=[source.metadata.row_group(i).num_rows for i in range(source.num_row_groups)],
                        summary=summary, validation_groups=sorted(groups))
        train(source, groups, args, identity, torch, tqdm)


def train(source, groups, args, identity, torch, tqdm):
    config, summary = identity["config"], identity["summary"]
    torch.manual_seed(config["seed"])
    cursor = dict(epoch=0, epoch_windows=0, optimizer_steps=0)
    state = None
    if args.resume:
        state = torch.load(args.resume / "training_state.pt", weights_only=True, map_location="cpu")
        if state["identity"] != identity:
            raise ValueError("Checkpoint data or settings differ from the selected run")
        cursor = state["cursor"]
    if cursor["epoch"] >= config["epochs"] or (
        args.max_steps is not None and cursor["optimizer_steps"] >= args.max_steps
    ):
        raise ValueError("The checkpoint has already reached the requested training limit")

    model_source = args.resume or args.model or summary["tokenizer"]
    model, tokenizer = load_edgecoder(
        model_source, args.resume or args.model or summary["tokenizer"], summary, initialize_head=args.resume is None,
    )
    model.cuda()
    optimizer = torch.optim.AdamW(model.parameters(), lr=config["learning_rate"], weight_decay=config["weight_decay"])
    if state is not None:
        optimizer.load_state_dict(state["optimizer"])
        torch.set_rng_state(state["cpu_rng"])
        torch.cuda.set_rng_state(state["cuda_rng"])
        del state

    args.output.mkdir(parents=True, exist_ok=False)
    events = args.output / "metrics.jsonl"
    log_event(events, dict(event="start", config=config, model=str(model_source), data=str(args.data),
                           train_path=str(args.data / "train.parquet"), train_size=identity["train_size"], validation_groups=len(groups),
                           flashdeberta=version("flashdeberta"), torch=torch.__version__,
                           validation_max_windows=args.validation_max_windows, **cursor))
    batch_size = config["batch_size"]
    effective_batch = batch_size * config["gradient_accumulation_steps"]

    def make_batch(rows):
        return collate(rows, tokenizer.pad_token_id, summary["mask_token_id"], summary["max_tokens"], torch)

    for epoch in range(cursor["epoch"], config["epochs"]):
        rows = windows(source, groups, validation=False, seed=config["seed"] + epoch)
        count = cursor["epoch_windows"]
        rows = islice(rows, count, None)
        chunk = list(islice(rows, effective_batch))
        if not chunk:
            raise ValueError("No supervised training windows remain in the epoch")
        with tqdm(desc=f"Epoch {epoch + 1}", unit="step") as progress:
            while chunk:
                stats = train_step(model, optimizer, chunk, batch_size, make_batch, torch)
                step = cursor["optimizer_steps"] + 1
                count += len(chunk)
                chunk = list(islice(rows, effective_batch))
                epoch_done = not chunk
                stop = args.max_steps is not None and step >= args.max_steps
                cursor = dict(epoch=epoch + int(epoch_done), epoch_windows=0 if epoch_done else count,
                              optimizer_steps=step)
                log_event(events, dict(event="train", step=step, epoch=epoch + 1, **stats))
                if step % CUDA_CACHE_CLEAR_INTERVAL == 0 or epoch_done or stop:
                    clear_training_cuda_cache(torch)
                    log_event(events, dict(event="cuda_cache_clear", step=step,
                                           cuda_allocated_mib=round(torch.cuda.memory_allocated() / 2**20, 1),
                                           cuda_reserved_mib=round(torch.cuda.memory_reserved() / 2**20, 1)))
                progress.set_postfix(loss=f"{stats['loss']:.4f}", step=step)
                progress.update()
                if epoch_done or stop:
                    val = windows(source, groups, validation=True, seed=config["seed"])
                    val = islice(val, args.validation_max_windows)
                    metrics = evaluate(model, val, batch_size, make_batch, torch)
                    clear_training_cuda_cache(torch)
                    log_event(events, dict(event="validation", step=step, epoch=epoch + 1, **metrics))
                    tqdm.write(f"Validation at step {step}: loss={metrics['loss']:.4f} F1={metrics['f1']:.4f}")
                if epoch_done or stop or step % config["checkpoint_every_steps"] == 0:
                    checkpoint = save_checkpoint(args.output, model, tokenizer, optimizer, identity, cursor, torch)
                    tqdm.write(f"Saved {checkpoint}")
                if stop:
                    return


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path(__file__).with_name("configs") / "training.json")
    parser.add_argument("--data", type=Path, default=Path("artifacts/prepared/windows"))
    parser.add_argument("--output", type=Path, default=Path("artifacts/training"))
    initial = parser.add_mutually_exclusive_group()
    initial.add_argument("--model", type=Path, help="Use a local copy of the pinned base weights")
    initial.add_argument("--resume", type=Path, help="Continue a checkpoint into a new output directory")
    parser.add_argument("--max-steps", type=int, help="Stop at this total optimizer step and save a checkpoint")
    parser.add_argument("--validation-max-windows", type=int, help="Limit validation for a smoke run")
    args = parser.parse_args()
    if args.output.exists():
        parser.error("--output must be a new directory")
    if any(value is not None and value < 1 for value in (args.max_steps, args.validation_max_windows)):
        parser.error("Step and validation limits must be positive")
    run(args)


if __name__ == "__main__":
    main()
