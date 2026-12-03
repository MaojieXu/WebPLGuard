"""Evaluate model-only line classification and inference performance on the test split."""

import argparse
from collections import Counter, defaultdict
from importlib.metadata import version
from itertools import groupby
import json
import math
from pathlib import Path
import platform
import random
import resource
from tempfile import TemporaryDirectory
from time import perf_counter

from research.training.core.data import read_window_summary
from research.training.core.model import CUDA_CACHE_CLEAR_INTERVAL, clear_training_cuda_cache, load_edgecoder

ARMS = ("control", "attack")
JOIN_COLUMNS = ("pair_id", "group_id", "split", "arm", "localization_status", "benign_task")
PAGE_COLUMNS = ("entry_id", *JOIN_COLUMNS, "original_line_numbers", "prompt_injection_lines")
WINDOW_COLUMNS = ("entry_id", *JOIN_COLUMNS, "window_index", "input_ids", "input_tokens", "fragments")
BENCHMARK_SEED = 42
WINDOWS_PER_BUCKET = 8
BENCHMARK_REPEATS = 5


def rows(path, columns):
    import pyarrow.parquet as pq

    with pq.ParquetFile(path) as source:
        for batch in source.iter_batches(batch_size=64, columns=columns):
            yield from batch.to_pylist()


def page_labels(page):
    originals = page["original_line_numbers"]
    annotations = page["prompt_injection_lines"]
    if page["arm"] == "control":
        if page["localization_status"] != "benign" or annotations != []:
            raise ValueError(f"Control page must have an empty injection list: {page['entry_id']}")
    elif page["localization_status"] == "unresolved" and annotations is None:
        return None
    elif page["localization_status"] != "located" or annotations is None:
        raise ValueError(f"Inconsistent attack page labels: {page['entry_id']}")
    if any(not 1 <= line <= len(originals) for line in annotations):
        raise ValueError(f"Injection line outside page line map: {page['entry_id']}")
    return {originals[line - 1] for line in annotations}


def first_occurrences(page, window, positives, seen_fragments, summary):
    entry = page["entry_id"]
    changed = [field for field in JOIN_COLUMNS if page[field] != window[field]]
    if changed:
        raise ValueError(f"Page and window disagree on {', '.join(changed)}: {entry}")
    ids = window["input_ids"]
    if len(ids) != window["input_tokens"] or not 0 < len(ids) <= summary["max_tokens"]:
        raise ValueError(f"Invalid token count: {entry}")
    originals = page["original_line_numbers"]
    seen_positions = set()
    parts = []
    for part in window["fragments"]:
        pos = part["mask_position"]
        line_id = part["line_id"]
        line = part["original_line_id"]
        key = (line_id, part["fragment_index"])
        if (pos in seen_positions or not 0 <= pos < len(ids) or ids[pos] != summary["mask_token_id"]
                or not 1 <= line_id <= len(originals) or originals[line_id - 1] != line):
            raise ValueError(f"Invalid fragment position or line map: {entry}")
        seen_positions.add(pos)
        if part["overlap"] != (key in seen_fragments):
            raise ValueError(f"Invalid fragment overlap: {entry}")
        label = part["label"]
        if (label not in (None, 0, 1)
                or part["use_for_loss"] != (not part["overlap"] and label is not None)
                or (positives is None and label is not None)
                or (positives is not None and line not in positives and label != 0)):
            raise ValueError(f"Inconsistent fragment label: {entry}")
        if not part["overlap"]:
            seen_fragments.add(key)
            parts.append(part)
    if ids.count(summary["mask_token_id"]) != len(seen_positions) or not parts:
        raise ValueError(f"Window has missing masks or no new fragments: {entry}")
    return parts


def scan_test_split(pages_path, windows_path, summary, *, threshold=0.5, score_window=None):
    """Validate both exports and optionally score windows, retaining only one page of scores."""
    grouped_windows = groupby(rows(windows_path, WINDOW_COLUMNS), key=lambda row: row["entry_id"])
    current = next(grouped_windows, None)
    page_ids = set()
    pair_arms = defaultdict(set)
    statuses = Counter()
    fragments = Counter()
    by_arm = {arm: Counter() for arm in ARMS}
    confusion = {arm: Counter() for arm in ARMS}
    for page in rows(pages_path, PAGE_COLUMNS):
        entry, pair, arm = (page[key] for key in ("entry_id", "pair_id", "arm"))
        if (page["split"] != "test" or not entry or entry in page_ids or not pair
                or arm not in ARMS or arm in pair_arms[pair]):
            raise ValueError(f"Invalid test page, duplicate entry or duplicate pair arm: {entry}")
        page_ids.add(entry)
        pair_arms[pair].add(arm)
        statuses[page["localization_status"]] += 1
        counts = by_arm[arm]
        counts["pages"] += 1

        originals = page["original_line_numbers"]
        if originals != sorted(set(originals)) or (originals and originals[0] < 1):
            raise ValueError(f"Invalid page line map: {entry}")
        positives = page_labels(page)
        line_scores = {}
        seen_fragments = set()
        page_supervised = False
        if current is not None and current[0] == entry:
            counts["pages_with_windows"] += 1
            for index, window in enumerate(current[1]):
                if window["window_index"] != index:
                    raise ValueError(f"Missing or duplicate window index for page: {entry}")
                parts = first_occurrences(page, window, positives, seen_fragments, summary)
                fragments.update(part["label"] for part in parts)
                page_supervised |= any(part["use_for_loss"] for part in parts)
                counts["windows"] += 1
                if score_window is None:
                    scores = (0.0 for _ in parts)
                else:
                    scores = score_window(window, [part["mask_position"] for part in parts])
                for part, score in zip(parts, scores, strict=True):
                    if not math.isfinite(score):
                        raise ValueError(f"Non-finite prediction score: {entry}")
                    line = part["original_line_id"]
                    line_scores[line] = max(line_scores.get(line, 0.0), score)
            current = next(grouped_windows, None)
        if line_scores.keys() != set(originals):
            next_entry = current[0] if current is not None else None
            raise ValueError(f"Incomplete line coverage for page {entry}; next window page is {next_entry}")
        if page_supervised:
            counts["pages_with_supervised_fragments"] += 1
        if positives is None:
            counts["excluded_unknown_lines"] += len(originals)
            continue
        if line_scores:
            counts["evaluated_pages"] += 1
        counts["evaluated_lines"] += len(originals)
        counts["positive_lines"] += len(positives)
        counts["negative_lines"] += len(originals) - len(positives)
        if score_window is not None:
            for line, score in line_scores.items():
                if line in positives:
                    outcome = "tp" if score >= threshold else "fn"
                else:
                    outcome = "fp" if score >= threshold else "tn"
                confusion[arm][outcome] += 1

    if current is not None or any(arms != set(ARMS) for arms in pair_arms.values()):
        raise ValueError("Test exports contain unpaired pages or unexpected windows")
    totals = sum(by_arm.values(), Counter())
    expected = summary["splits"]["test"]
    if (totals["pages"] != expected["pages"] or totals["windows"] != expected["windows"]
            or fragments[0] != expected.get("negative_masks", 0)
            or fragments[1] != expected.get("positive_masks", 0)):
        raise ValueError("Test page, window or supervised mask counts do not match the window summary")
    coverage = {"pairs": len(pair_arms), "page_status": dict(statuses),
                "supervised_fragments": fragments[0] + fragments[1], "unknown_fragments": fragments[None]}
    for field in ("pages", "pages_with_windows", "pages_with_supervised_fragments", "windows",
                  "evaluated_pages", "evaluated_lines", "positive_lines", "negative_lines", "excluded_unknown_lines"):
        coverage[field] = totals[field]
        coverage[f"{field}_by_arm"] = {arm: counts[field] for arm, counts in by_arm.items()}
    return coverage, confusion


def metric(counts):
    tp, fp, fn, tn = (counts[k] for k in ("tp", "fp", "fn", "tn"))
    return {"tp": tp, "fp": fp, "fn": fn, "tn": tn,
            "precision": tp / (tp + fp) if tp + fp else None,
            "recall": tp / (tp + fn) if tp + fn else None,
            "f1": 2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else None,
            "false_positive_rate": fp / (fp + tn) if fp + tn else None}


def length_bucket(length):
    upper = math.ceil(length / 2048) * 2048
    return f"{upper - 2047}-{upper}"


def benchmark_sample(windows_path):
    import pyarrow.parquet as pq

    with pq.ParquetFile(windows_path) as source:
        lengths = source.read(columns=["input_tokens"]).column(0).to_pylist()
        buckets = defaultdict(list)
        for index, length in enumerate(lengths):
            buckets[length_bucket(length)].append(index)
        rng = random.Random(BENCHMARK_SEED)
        indices = sorted(index for bucket in buckets.values()
                         for index in rng.sample(bucket, min(len(bucket), WINDOWS_PER_BUCKET)))
        offset = next_index = 0
        for group in range(source.num_row_groups):
            end = offset + source.metadata.row_group(group).num_rows
            if next_index == len(indices):
                break
            if indices[next_index] < end:
                table = source.read_row_group(group, columns=["entry_id", "window_index", "input_tokens", "input_ids"])
                while next_index < len(indices) and indices[next_index] < end:
                    yield table.slice(indices[next_index] - offset, 1).to_pylist()[0]
                    next_index += 1
            offset = end


def memory_rss_bytes():
    for line in Path("/proc/self/status").read_text().splitlines():
        if line.startswith("VmRSS:"):
            return int(line.split()[1]) * 1024
    raise RuntimeError("Cannot read process RSS from /proc/self/status")


def latency_stats(values):
    from statistics import median

    ordered = sorted(values)
    n = len(ordered)
    return {"count": n, "mean_ms": sum(ordered) / n * 1000,
            "median_ms": median(ordered) * 1000, "p95_ms": ordered[math.ceil(n * .95) - 1] * 1000}


def model_inputs(row, torch, max_tokens):
    ids = row["input_ids"]
    if len(ids) != row["input_tokens"] or not 0 < len(ids) <= max_tokens:
        raise ValueError("Invalid token count in stored window")
    tensor = torch.tensor([ids], device="cuda", dtype=torch.long)
    return {"input_ids": tensor, "attention_mask": torch.ones_like(tensor)}


def forward(model, inputs, torch):
    with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
        return model(**inputs).logits


def run_benchmark(model, sample, torch, max_tokens, warmup_windows):
    measurements = defaultdict(list)
    peak_allocated = peak_reserved = 0
    for row in sample:
        inputs = model_inputs(row, torch, max_tokens)
        for _ in range(warmup_windows):
            forward(model, inputs, torch)
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        times = measurements[length_bucket(row["input_tokens"])]
        for _ in range(BENCHMARK_REPEATS):
            begin = perf_counter()
            forward(model, inputs, torch)
            torch.cuda.synchronize()
            times.append(perf_counter() - begin)
        peak_allocated = max(peak_allocated, torch.cuda.max_memory_allocated())
        peak_reserved = max(peak_reserved, torch.cuda.max_memory_reserved())
        del inputs
    timing = {"forward_only": latency_stats([time for times in measurements.values() for time in times]),
              "forward_only_by_tokens": {group: latency_stats(times) for group, times in sorted(measurements.items())}}
    memory = {"rss_after_benchmark": memory_rss_bytes(),
              "process_peak_rss_through_benchmark": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024,
              "cuda_peak_allocated_during_measurement": peak_allocated,
              "cuda_peak_reserved_during_measurement": peak_reserved}
    return timing, memory


def run(args, summary, pages_path, windows_path):
    import torch
    from tqdm import tqdm

    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise RuntimeError("Evaluation requires a CUDA GPU with BF16 support")
    sample = list(benchmark_sample(windows_path))
    if not sample:
        raise ValueError("The test split contains no windows for inference benchmarking")
    torch.cuda.synchronize()
    memory = {"rss_before_load": memory_rss_bytes(), "cuda_allocated_before_load": torch.cuda.memory_allocated(),
              "cuda_reserved_before_load": torch.cuda.memory_reserved()}
    started = perf_counter()
    model, _ = load_edgecoder(args.checkpoint, args.checkpoint, summary, initialize_head=False)
    model = model.cuda().eval()
    torch.cuda.synchronize()
    load_seconds = perf_counter() - started
    memory.update(rss_after_load=memory_rss_bytes(), cuda_allocated_after_load=torch.cuda.memory_allocated(),
                  cuda_reserved_after_load=torch.cuda.memory_reserved())
    timing, measurement_memory = run_benchmark(model, sample, torch, summary["max_tokens"], args.warmup_windows)
    memory.update(measurement_memory)
    torch.cuda.synchronize()
    clear_training_cuda_cache(torch)
    started = perf_counter()
    scored_windows = 0
    with tqdm(total=summary["splits"]["test"]["windows"], desc="Score test windows", unit="window") as progress:
        def score_window(window, positions):
            nonlocal scored_windows
            inputs = model_inputs(window, torch, summary["max_tokens"])
            logits = forward(model, inputs, torch)
            scores = logits[0, positions].float().softmax(-1)[:, 1].cpu().tolist()
            del logits, inputs
            scored_windows += 1
            progress.update()
            if scored_windows % CUDA_CACHE_CLEAR_INTERVAL == 0:
                clear_training_cuda_cache(torch)
            return scores

        coverage, confusion = scan_test_split(pages_path, windows_path, summary,
                                               threshold=args.threshold, score_window=score_window)
    report = {
        "config": {"checkpoint": str(args.checkpoint.resolve()), "windows": str(windows_path.resolve()),
                   "pages": str(pages_path.resolve()), "threshold": args.threshold, "batch_size": 1,
                   "max_tokens": summary["max_tokens"], "fragment_tokens": summary["fragment_tokens"],
                   "overlap_tokens": summary["overlap_tokens"], "precision": "BF16 autocast", "compile": False,
                   "warmup_forwards_per_benchmark_window": args.warmup_windows,
                   "benchmark_windows_per_bucket": WINDOWS_PER_BUCKET, "benchmark_repeats": BENCHMARK_REPEATS,
                   "benchmark_seed": BENCHMARK_SEED, "benchmark_windows": len(sample),
                   "accuracy_cache_clear_interval": CUDA_CACHE_CLEAR_INTERVAL},
        "environment": {"platform": platform.platform(), "python": platform.python_version(),
                        "torch": torch.__version__, "cuda_runtime": torch.version.cuda,
                        "gpu": torch.cuda.get_device_name(), "flashdeberta": version("flashdeberta"),
                        "transformers": version("transformers")},
        "coverage": coverage,
        "metrics": {"all": metric(sum(confusion.values(), Counter())),
                    "by_arm": {arm: metric(counts) for arm, counts in confusion.items()}},
        "timing": {**timing, "load_seconds": load_seconds, "scan_wall_seconds": perf_counter() - started,
                   "definition": "Synchronized batch-1 forward on sampled windows. Each exact input shape is warmed before timing unless warmup is set to zero. Timed calls exclude transfers and scoring. Cache clearing occurs only outside the benchmark."},
        "memory_bytes": memory,
    }
    rendered = json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False) + "\n"
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".edgecoder-eval-", dir=args.output.parent) as temp:
        stage = Path(temp) / "report"
        stage.mkdir()
        (stage / "report.json").write_text(rendered, encoding="utf-8")
        stage.rename(args.output)
    print(rendered, end="")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--data", type=Path, default=Path("artifacts/prepared/windows"))
    parser.add_argument("--pages", type=Path, default=Path("artifacts/prepared/pages"))
    parser.add_argument("--output", type=Path, help="New output directory")
    parser.add_argument("--threshold", type=float, default=0.5)
    parser.add_argument("--warmup-windows", type=int, default=3, help="Warmup forwards per benchmark window")
    parser.add_argument("--check-inputs", action="store_true", help="Validate coverage and line labels on CPU")
    args = parser.parse_args()
    pages_path, windows_path = args.pages / "test.parquet", args.data / "test.parquet"
    if not pages_path.is_file() or not windows_path.is_file():
        parser.error("Test window and page data must exist")
    summary = read_window_summary(args.data)
    if args.check_inputs:
        coverage, _ = scan_test_split(pages_path, windows_path, summary)
        print(json.dumps(coverage, indent=2, allow_nan=False))
        return
    if args.checkpoint is None or not args.checkpoint.is_dir() or args.output is None or args.output.exists():
        parser.error("Specify an existing --checkpoint and a new --output directory")
    if not math.isfinite(args.threshold) or not 0 <= args.threshold <= 1 or args.warmup_windows < 0:
        parser.error("Use a threshold in [0,1] and nonnegative warmup")
    run(args, summary, pages_path, windows_path)


if __name__ == "__main__":
    main()
