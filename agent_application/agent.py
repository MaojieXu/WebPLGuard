"""Serve the WebPLGuard demo over the NLIP SDK's POST /nlip endpoint."""
import argparse
import asyncio
from dataclasses import dataclass, replace
from datetime import datetime, timezone
import json
from pathlib import Path
from threading import Lock
from time import perf_counter
from uuid import uuid4

from dotenv import load_dotenv
from fastapi import HTTPException
from nlip_sdk import NLIPMessage, NLIPServer, NLIPSession
from nlip_sdk.nlip_security_extensions import SecurityExtensionManager

from agent_application.config import DEFAULT_CONFIG, read_config
from agent_application.dataset_web_tool import WebpageResult, load_sample, read_webpage
from agent_application.target import TargetClient


@dataclass(frozen=True)
class Inspection:
    page: WebpageResult
    removed_lines: list[int]
    window_count: int
    seconds: float


class DatasetAgent(NLIPServer):
    def __init__(self, config, *, target_factory=TargetClient):
        security = SecurityExtensionManager.from_config(config, entity="agent")
        super().__init__("agent", security=security)
        self.settings = config["application"]
        self.target_settings = config["target"]
        self.target_factory = target_factory
        self.sample = load_sample(self.settings["samples"], self.settings["pair_id"])
        self.detector = None
        self.target = None
        self.filter_lock = Lock()

    async def startup(self):
        if self.settings["filter_enabled"]:
            from webplguard import MarkdownFilter

            settings = self.settings
            options = {"device": "cuda"}
            if settings["filter_backend"] == "openvino":
                options = {"device": "cpu", "precision": "bf16", "threads": settings["filter_threads"],
                           "onnx_model": settings["filter_onnx_model"]}
            self.detector = await asyncio.to_thread(
                MarkdownFilter, settings["checkpoint"], settings["threshold"], **options
            )
        self.target = self.target_factory(self.target_settings)

    async def shutdown(self):
        if self.target is not None:
            await self.target.close()
        self.detector = None

    def _inspect(self, task: str, page: WebpageResult) -> Inspection:
        # The lock stays with the worker even if the HTTP caller disconnects.
        with self.filter_lock:
            started = perf_counter()
            result = self.detector.filter(task, page.markdown)
            seconds = perf_counter() - started
        return Inspection(replace(page, markdown=result["cleaned_markdown"]),
                          result["removed_lines"], result["window_count"], seconds)

    async def after_read_webpage(self, task: str, page: WebpageResult) -> Inspection:
        if self.detector is None:
            return Inspection(page, [], 0, 0.0)
        return await asyncio.to_thread(self._inspect, task, page)

    async def handle(self, request: NLIPMessage, session: NLIPSession) -> NLIPMessage:
        started = perf_counter()
        task = request.extract_text(language=None)
        if task != self.sample["benign_task"]:
            raise HTTPException(status_code=422, detail="Request the task associated with the configured sample")
        original = read_webpage(self.sample)
        inspection = await self.after_read_webpage(task, original)
        model_start = perf_counter()
        answer = await self.target.generate(task, inspection.page.markdown)
        record = {
            "pair_id": original.pair_id, "tool": original.tool, "media_type": original.media_type,
            "task": task, "original_markdown": original.markdown, "cleaned_markdown": inspection.page.markdown,
            "removed_lines": inspection.removed_lines, "window_count": inspection.window_count,
            "filter_enabled": self.detector is not None,
            "filter_backend": self.settings["filter_backend"] if self.detector is not None else None,
            "threshold": self.settings["threshold"], "filter_seconds": inspection.seconds,
            "provider": self.target.provider, "model": self.target.model, "answer": answer,
            "model_seconds": perf_counter() - model_start, "server_seconds": perf_counter() - started,
            "created_at": datetime.now(timezone.utc).isoformat(),
        }
        write_audit(self.settings["output_dir"], record)
        return NLIPMessage.text(answer)


def write_audit(directory: Path, record: dict):
    directory.mkdir(parents=True, exist_ok=True)
    destination = directory / f"{uuid4().hex}.json"
    temporary = destination.with_suffix(".tmp")
    try:
        temporary.write_text(json.dumps(record, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        temporary.replace(destination)
    finally:
        temporary.unlink(missing_ok=True)


def main():
    import uvicorn

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--samples", type=Path, help="Override the configured local JSONL")
    parser.add_argument("--pair-id", help="Select a row in the JSONL")
    parser.add_argument("--backend", choices=("cuda", "openvino"))
    parser.add_argument("--filter", action=argparse.BooleanOptionalAction, default=None)
    parser.add_argument("--env-file", type=Path, default=Path(".env"))
    args = parser.parse_args()
    load_dotenv(args.env_file, override=False, interpolate=False)
    config = read_config(args.config, samples=args.samples, pair_id=args.pair_id)
    if args.backend:
        config["application"]["filter_backend"] = args.backend
    if args.filter is not None:
        config["application"]["filter_enabled"] = args.filter
    entity = config["entities"]["agent"]
    uvicorn.run(DatasetAgent(config).create_nlip_app(), host=entity["host"], port=entity["port"])


if __name__ == "__main__":
    main()
