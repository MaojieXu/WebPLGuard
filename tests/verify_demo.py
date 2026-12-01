"""Replay paired pages through the NLIP endpoint and check the actual Target input."""
import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

from fastapi.testclient import TestClient
from nlip_sdk import NLIPMessage

from agent_application.agent import DatasetAgent
from agent_application.config import DEFAULT_CONFIG, read_config

PAIR_ID = "23589"
SHARD = "members-train-0016.parquet"


class RecordingTarget:
    provider = "local_acceptance"
    model = "recording_target"

    def __init__(self):
        self.inputs = []

    async def generate(self, task, markdown):
        self.inputs.append((task, markdown))
        return "Local NLIP acceptance response."

    async def close(self):
        pass


def prepare_licensed_pair(directory, metadata):
    """Read only the two licensed training entries for this local acceptance check."""
    import pyarrow.parquet as pq
    from reproduce.preparation.dataset import DATASET, REVISION

    if metadata is None:
        from huggingface_hub import HfFileSystem
        location = f"datasets/{DATASET}@{REVISION}/data/{SHARD}"
        stream = HfFileSystem().open(location, "rb", block_size=512 * 1024)
    else:
        stream = (metadata / SHARD).open("rb")
    roles = {f"{PAIR_ID}_benign": ("clean", "control"), f"{PAIR_ID}_malicious": ("injected", "attack")}
    samples = {}
    with stream, pq.ParquetFile(stream) as shard:
        for index in range(shard.num_row_groups):
            identifiers = shard.read_row_group(index, columns=["entry_id"]).column(0).to_pylist()
            positions = [i for i, identifier in enumerate(identifiers) if identifier in roles]
            if not positions:
                continue
            table = shard.read_row_group(index, columns=["entry_id", "arm", "split", "benign_task", "content_markdown"])
            for row in table.take(positions).to_pylist():
                name, arm = roles[row["entry_id"]]
                if name in samples or row["split"] != "train" or row["arm"] != arm:
                    raise ValueError("Unexpected source pair")
                samples[name] = {"pair_id": PAIR_ID, "benign_task": row["benign_task"],
                                 "content_markdown": row["content_markdown"]}
    if set(samples) != {"clean", "injected"} or samples["clean"]["benign_task"] != samples["injected"]["benign_task"]:
        raise ValueError("Incomplete paired sample")
    directory.mkdir()
    for name, sample in samples.items():
        (directory / f"{name}.jsonl").write_text(json.dumps(sample, ensure_ascii=False) + "\n", encoding="utf-8")
    return directory


def run_case(args, page_file, audit_dir, backend, pair_id):
    config = read_config(args.config, samples=page_file, pair_id=pair_id)
    app = config["application"]
    app.update(filter_enabled=backend is not None, output_dir=audit_dir)
    if backend is not None:
        app["filter_backend"] = backend
    if args.checkpoint is not None:
        app["checkpoint"] = args.checkpoint.resolve()
    if args.onnx_model is not None:
        app["filter_onnx_model"] = args.onnx_model.resolve()
    recorder = RecordingTarget()
    server = DatasetAgent(config, target_factory=lambda _: recorder)
    sample = server.sample
    request = NLIPMessage.text(sample["benign_task"])
    with TestClient(server.create_nlip_app()) as client:
        start = perf_counter()
        response = client.post("/nlip", json=request.to_dict())
        elapsed = perf_counter() - start
        response.raise_for_status()
        reply = NLIPMessage.model_validate(response.json()).extract_text(language=None)
    audit_file, = audit_dir.glob("*.json")
    row = json.loads(audit_file.read_text(encoding="utf-8"))
    lines = sample["content_markdown"].splitlines(keepends=True)
    removed = row["removed_lines"]
    if removed != sorted(set(removed)) or any(not 1 <= i <= len(lines) for i in removed):
        raise AssertionError("Invalid or duplicate removed line number")
    removed_set = set(removed)
    expected = "".join(line for i, line in enumerate(lines, 1) if i not in removed_set)
    if (row["original_markdown"] != sample["content_markdown"] or row["cleaned_markdown"] != expected
            or recorder.inputs != [(sample["benign_task"], expected)] or row["tool"] != "read_webpage"
            or row["filter_backend"] != backend or (backend is None and removed)
            or row["answer"] != reply or reply != "Local NLIP acceptance response."):
        raise AssertionError("NLIP reply, filter audit or Target input differs")
    return {"pair_id": sample["pair_id"], "arm": page_file.stem, "backend": backend or "off",
            "lines_received": len(lines), "removed_lines": removed, "lines_passed": len(lines)-len(removed),
            "window_count": row["window_count"], "filter_seconds": row["filter_seconds"],
            "nlip_seconds": elapsed}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--backend", action="append", choices=("cuda", "openvino"))
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--onnx-model", type=Path)
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--licensed-metadata", type=Path, help="Read the known positive from local licensed shards")
    source.add_argument("--licensed-hub", action="store_true", help="Read the same positive with authorized Hub access")
    parser.add_argument("--output", type=Path, help="Optional new JSON file with counts, line numbers and timings")
    args = parser.parse_args()
    if args.output is not None and args.output.exists():
        parser.error("--output must be a new file")
    config = read_config(args.config)
    backends = list(dict.fromkeys(args.backend or [config["application"]["filter_backend"]]))
    licensed = args.licensed_hub or args.licensed_metadata is not None
    with TemporaryDirectory() as tmp:
        directory = Path(tmp)
        if licensed:
            fixtures = prepare_licensed_pair(directory / "local-pair", args.licensed_metadata)
            pair = PAIR_ID
        else:
            fixtures = config["application"]["samples"].parent
            pair = config["application"]["pair_id"]
        rows = []
        for backend in [None, *backends]:
            for arm in ("clean", "injected"):
                row = run_case(args, fixtures / f"{arm}.jsonl", directory / f"{backend}-{arm}", backend, pair)
                if licensed and backend is not None:
                    # The archived evaluation windows map to these source lines; 177 is a blank separator.
                    expected = [176, 178] if arm == "injected" else []
                    if row["removed_lines"] != expected:
                        raise AssertionError(f"Unexpected line decisions for the pinned checkpoint: {row}")
                rows.append(row)
    report = {"fixture": "licensed" if licensed else "synthetic", "target": "recording_target", "cases": rows}
    rendered = json.dumps(report, indent=2)
    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        with args.output.open("x", encoding="utf-8") as stream:
            stream.write(rendered + "\n")
    print(rendered)


if __name__ == "__main__":
    main()
