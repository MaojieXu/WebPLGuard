"""Measure the complete filter call on a fixed set of full Markdown pages."""
import argparse
from importlib.metadata import PackageNotFoundError, version
import json
import math
from pathlib import Path
import platform
from statistics import mean, median
from time import perf_counter

import pyarrow.dataset as ds
import torch
from transformers import AutoTokenizer
from webplguard.filter import MarkdownFilter
from .core.onnx_backend import export_model, load_ort, onnx_weight_precision

HERE = Path(__file__).resolve().parents[1]
BACKENDS = ("torch-cpu", "openvino", "ort-openvino", "ort-cpu")


def load_pages(directory, selected, tokenizer):
    entries = [item["pair_id"] + "_malicious" for item in selected]
    shards = sorted(directory.glob("members-train-*.parquet"))
    if not shards:
        raise FileNotFoundError(f"No metadata shards in {directory}")
    table = ds.dataset(shards, format="parquet").to_table(
        columns=["entry_id", "split", "arm", "benign_task", "content_markdown"],
        filter=ds.field("entry_id").isin(entries))
    rows = {row["entry_id"]: row for row in table.to_pylist()}
    if len(entries) != len(set(entries)) or len(table) != len(entries) or set(rows) != set(entries):
        raise ValueError("Benchmark pages missing or duplicated")
    pages = []
    for entry, item in zip(entries, selected, strict=True):
        row = rows[entry]
        n = len(tokenizer.encode(row["content_markdown"], add_special_tokens=False, verbose=False))
        if row["split"] != "train" or row["arm"] != "attack" or n != item["raw_markdown_tokens"]:
            raise ValueError(f"Unexpected page source or raw token count for {entry}")
        pages.append((item["pair_id"], row))
    return pages


def measure(detector, pages, repeats):
    def run(row):
        return detector.filter(row["benign_task"], row["content_markdown"])

    run(pages[len(pages) // 2][1])
    laps, predictions = [], {}
    for iteration in range(repeats):
        for pair, row in pages:
            start = perf_counter()
            result = run(row)
            seconds = perf_counter() - start
            value = {"removed_lines": result["removed_lines"], "windows": result["window_count"]}
            if iteration and predictions[pair] != value:
                raise RuntimeError(f"Prediction changed between repeats for {pair}")
            laps.append(seconds)
            predictions[pair] = value
    return {"mean_ms": mean(laps) * 1000, "median_ms": median(laps) * 1000,
            "p95_ms": sorted(laps)[math.ceil(.95 * len(laps)) - 1] * 1000,
            "seconds_per_pass": sum(laps) / repeats, "predictions": predictions}


EXECUTION_BACKENDS = {
    "torch-cpu": "PyTorch CPU", "openvino": "OpenVINO CPU",
    "ort-openvino": "OpenVINOExecutionProvider", "ort-cpu": "CPUExecutionProvider",
}


def detector_for(args, threshold, report):
    if args.backend == "torch-cpu":
        return MarkdownFilter(args.checkpoint, threshold, device="cpu", precision=args.precision)
    precision = "bf16" if args.backend == "ort-cpu" else "fp32"
    if args.onnx is None:
        path = args.output_dir / f"deberta_{precision}.onnx"
        export_model(args.checkpoint, path, precision)
    else:
        path = args.onnx
        if not path.is_file():
            raise FileNotFoundError(path)
    graph_precision = onnx_weight_precision(path)
    report["onnx_graph_precision"] = graph_precision
    if graph_precision != precision:
        raise ValueError(f"{args.backend} requires a {precision} ONNX graph, got {graph_precision}")
    if args.backend == "openvino":
        return MarkdownFilter(args.checkpoint, threshold, device="cpu", precision="bf16",
                              onnx_model=path, threads=args.threads)
    predict = load_ort(path, args.threads, args.backend == "ort-openvino")
    return MarkdownFilter(args.checkpoint, threshold, device="cpu", precision="bf16", cpu_predictor=predict)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--metadata", type=Path, default=Path("artifacts/metadata"))
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--config", type=Path, default=HERE / "configs/benchmark.json")
    parser.add_argument("--output-dir", type=Path, required=True, help="New directory")
    parser.add_argument("--backend", choices=BACKENDS, required=True)
    parser.add_argument("--precision", choices=("fp32","bf16","int8"), default="bf16",
                        help="CPU eager precision; all other backends use bf16")
    parser.add_argument("--threads", type=int, help="Default: configured CPU thread count")
    parser.add_argument("--onnx", type=Path, help="Existing matching ONNX graph; default: export on demand")
    parser.add_argument("--limit", type=int, help="First N fixed pages for a smoke run")
    parser.add_argument("--repeats", type=int)
    args = parser.parse_args()
    config = json.loads(args.config.read_text(encoding="utf-8"))
    if args.threads is None:
        args.threads = config["cpu_threads"]
    repeats = config["repeats"] if args.repeats is None else args.repeats
    selected = config["pages"]
    if args.limit is not None:
        if not 1 <= args.limit <= len(selected):
            parser.error("--limit outside the fixed page list")
        selected = selected[:args.limit]
    if args.threads < 1 or repeats < 1 or (args.backend != "torch-cpu" and args.precision != "bf16"):
        parser.error("Invalid precision, thread count or repeats for the backend")
    if args.onnx and args.backend == "torch-cpu":
        parser.error("--onnx applies only to an ONNX backend")
    torch.set_num_threads(args.threads)
    torch.set_num_interop_threads(1)
    tokenizer = AutoTokenizer.from_pretrained(args.checkpoint, local_files_only=True)
    pages = load_pages(args.metadata, selected, tokenizer)
    args.output_dir.mkdir(parents=True, exist_ok=False)
    report = {"backend": args.backend, "checkpoint": args.checkpoint.name, "pages": selected,
              "threads": args.threads, "repeats": repeats, "threshold": config["threshold"],
              "requested_inference_precision": args.precision, "onnx_graph_precision": None,
              "execution_backend": None, "batch_size": 1, "platform": platform.platform(), "versions": {},
              "input_preprocessing": "training_nonblank_lines",
              "published_gpu_reference_preprocessing": "raw_markdown_including_blank_lines"}
    for package in ("torch", "transformers", "onnx", "onnxruntime", "onnxruntime-openvino", "openvino"):
        try:
            report["versions"][package] = version(package)
        except PackageNotFoundError:
            pass
    try:
        detector = detector_for(args, config["threshold"], report)
        report["execution_backend"] = EXECUTION_BACKENDS[args.backend]
        report.update(status="ok", **measure(detector, pages, repeats))
        reference = json.loads((HERE / "results/benchmark.json").read_text(encoding="utf-8"))
        ref = reference["results"]["cuda_bf16"]["predictions"]
        report["differs_from_published_gpu"] = [
            pair for pair, prediction in report["predictions"].items() if ref.get(pair) != prediction]
    except Exception as exc:
        report.update(status="error", error=f"{type(exc).__name__}: {exc}")
    rendered = json.dumps(report, indent=2, allow_nan=False)
    (args.output_dir / "summary.json").write_text(rendered + "\n", encoding="utf-8")
    print(rendered)
    return int(report["status"] != "ok")


if __name__ == "__main__":
    raise SystemExit(main())
