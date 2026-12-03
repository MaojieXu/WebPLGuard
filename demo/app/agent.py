"""Serve the WebPLGuard demo over the NLIP SDK's POST /nlip endpoint."""
import argparse
import asyncio
from contextvars import ContextVar
from dataclasses import dataclass, replace
from datetime import datetime, timezone
import json
import os
from importlib.resources import files
from pathlib import Path
from tempfile import NamedTemporaryFile
from threading import Lock
from time import perf_counter
from uuid import uuid4

from dotenv import load_dotenv
from fastapi import HTTPException
from nlip_sdk import NLIPMessage, NLIPServer, NLIPSession
from nlip_sdk.nlip import AllowedFormat
from nlip_sdk.nlip_security_extensions import SecurityBlockedError, SecurityExtensionManager

from demo.app.config import DEFAULT_CONFIG, read_config
from demo.app.dataset_web_tool import WebpageResult, load_sample, read_webpage
from demo.app.target import TargetClient
from demo.app.errors import FilterError, TargetAPIError, TargetEmptyError, TargetIncompleteError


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
        self.demo_target = None
        self.target_lock = asyncio.Lock()
        self.demo_exchange: ContextVar[dict | None] = ContextVar("demo_exchange", default=None)
        self.filter_lock = Lock()
        self.exchange_audit: ContextVar[dict | None] = ContextVar("exchange_audit", default=None)

    async def startup(self):
        if self.settings["filter_enabled"]:
            from webplguard import MarkdownFilter

            settings = self.settings
            options = {"device": "cpu", "precision": "bf16", "threads": settings["filter_threads"],
                       "onnx_model": settings["filter_onnx_model"]}
            self.detector = await asyncio.to_thread(
                MarkdownFilter, settings["checkpoint"], settings["threshold"], **options
            )

    async def get_target(self, *, demo=False):
        async with self.target_lock:
            if demo:
                if self.demo_target is None:
                    settings = dict(self.target_settings)
                    if settings.get("provider", "opencode_go") == "opencode_go":
                        experiment = json.loads(files("research").joinpath("configs/agent.json").read_text(encoding="utf-8"))
                        target = experiment["target"]
                        settings["opencode_go"] = {**settings.get("opencode_go", {}),
                                                   "model": target["model"], "temperature": target["temperature"],
                                                   "reasoning_effort": target["reasoning_effort"],
                                                   "max_output_tokens": target["max_tokens"],
                                                   "system_prompt": experiment["target_prompt"]}
                    self.demo_target = self.target_factory(settings)
                return self.demo_target
            if self.target is None:
                self.target = self.target_factory(self.target_settings)
            return self.target

    async def shutdown(self):
        if self.target is not None:
            await self.target.close()
        if self.demo_target is not None and self.demo_target is not self.target:
            await self.demo_target.close()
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
        try:
            return await asyncio.to_thread(self._inspect, task, page)
        except Exception as exc:
            raise FilterError(str(exc)) from exc

    async def process_exchange(self, request: NLIPMessage) -> NLIPMessage:
        record = {}
        token = self.exchange_audit.set(record)
        try:
            reply = await super().process_exchange(request)
            if record:
                draft = NLIPMessage.text(record["target_answer"])
                parts = [part for part in reply.iter_parts() if part.format != AllowedFormat.token]
                record.update(egress_status="allowed" if parts == list(draft.iter_parts()) else "replaced",
                              answer=reply.extract_text(language=None))
            return reply
        except SecurityBlockedError as exc:
            if record:
                record.update(egress_status="blocked", answer=None, blocking_extension=exc.extension)
            raise
        finally:
            self.exchange_audit.reset(token)
            if record and "egress_status" in record:
                write_audit(self.settings["output_dir"], record)

    async def handle(self, request: NLIPMessage, session: NLIPSession) -> NLIPMessage:
        started = perf_counter()
        task = request.extract_text(language=None)
        demo = self.demo_exchange.get()
        if demo is None and task != self.sample["benign_task"]:
            raise HTTPException(status_code=422, detail="Request the task associated with the configured sample")
        if demo is None:
            original = read_webpage(self.sample)
        else:
            parts = [part for part in request.iter_parts() if part.matches(AllowedFormat.structured, "json", "webplguard_demo")]
            if len(parts) != 1 or not isinstance(parts[0].content, dict):
                raise HTTPException(status_code=422, detail="Expected one structured demo tool result")
            page = parts[0].content
            if (not isinstance(page.get("sample_id"), str) or not isinstance(page.get("markdown"), str)
                    or type(page.get("filter_enabled")) is not bool):
                raise HTTPException(status_code=422, detail="Invalid structured demo tool result")
            demo["filter_enabled"] = page["filter_enabled"]
            original = WebpageResult(page["sample_id"], page["markdown"])
        try:
            if demo is not None and not demo["filter_enabled"]:
                inspection = Inspection(original, [], 0, 0.0)
            else:
                inspection = await self.after_read_webpage(task, original)
        except FilterError:
            if demo is not None:
                demo["failure"] = {"code": "filter_error", "message": "Filter failed. Check the server log and model configuration."}
            raise
        if demo is not None and demo["filter_enabled"]:
            demo["inspection"] = inspection
        model_start = perf_counter()
        try:
            target = await self.get_target(demo=demo is not None)
            answer = await target.generate(task, inspection.page.markdown)
            if not isinstance(answer, str) or not answer.strip():
                raise TargetEmptyError("Target returned an empty response.")
        except (TargetEmptyError, TargetIncompleteError, TargetAPIError) as exc:
            if demo is not None:
                code = ("target_empty" if isinstance(exc, TargetEmptyError) else
                        "target_incomplete" if isinstance(exc, TargetIncompleteError) else "target_api_error")
                demo["failure"] = {"code": code, "message": str(exc)}
            raise
        except Exception:
            if demo is not None:
                demo["failure"] = {"code": "target_api_error", "message": "Target API request failed. Check the API key, URL and model settings."}
            raise
        record = {
            "pair_id": original.pair_id, "tool": original.tool, "media_type": original.media_type,
            "task": task, "original_markdown": original.markdown, "cleaned_markdown": inspection.page.markdown,
            "removed_lines": inspection.removed_lines, "window_count": inspection.window_count,
            "filter_enabled": self.detector is not None and (demo is None or demo["filter_enabled"]),
            "filter_backend": "openvino" if self.detector is not None and (demo is None or demo["filter_enabled"]) else None,
            "threshold": self.settings["threshold"], "filter_seconds": inspection.seconds,
            "provider": target.provider, "model": target.model, "target_answer": answer,
            "model_seconds": perf_counter() - model_start, "server_seconds": perf_counter() - started,
            "created_at": datetime.now(timezone.utc).isoformat(),
        }
        pending = self.exchange_audit.get()
        if pending is not None:
            pending.update(record)
        if demo is not None:
            demo["record"] = record
        return NLIPMessage.text(answer)


def write_audit(directory: Path, record: dict):
    directory.mkdir(parents=True, exist_ok=True)
    destination = directory / f"{uuid4().hex}.json"
    with NamedTemporaryFile(mode="w", dir=directory, suffix=".tmp", encoding="utf-8", delete=False) as stream:
        temporary = Path(stream.name)
        try:
            stream.write(json.dumps(record, ensure_ascii=False, indent=2) + "\n")
            stream.close()
            temporary.replace(destination)
        finally:
            temporary.unlink(missing_ok=True)


def main():
    import uvicorn

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--samples", type=Path, help="Override the configured local JSONL")
    parser.add_argument("--pair-id", help="Select a row in the JSONL")
    parser.add_argument("--filter", action=argparse.BooleanOptionalAction, default=None)
    parser.add_argument("--env-file", type=Path, default=Path(".env"))
    args = parser.parse_args()
    load_dotenv(args.env_file, override=False, interpolate=False)
    google_login = os.getenv("GOOGLE_LOGIN", "off").strip().lower()
    if google_login not in {"on", "off"}:
        parser.error("GOOGLE_LOGIN must be on or off")
    config = read_config(args.config, samples=args.samples, pair_id=args.pair_id)
    if args.filter is not None:
        config["application"]["filter_enabled"] = args.filter
    entity = config["entities"]["agent"]
    agent = DatasetAgent(config)
    app = agent.create_nlip_app()
    from demo.app.auth import install_demo_page, install_google_login

    if google_login == "on":
        try:
            install_google_login(app, agent.sample["benign_task"])
        except ValueError as exc:
            parser.error(str(exc))
    else:
        install_demo_page(app, agent.sample["benign_task"])
    from demo.app.demo import install_demo_routes

    install_demo_routes(app, agent)
    # OAuth callback query strings contain short-lived authorization codes.
    uvicorn.run(app, host=entity["host"], port=entity["port"], access_log=google_login != "on")


if __name__ == "__main__":
    main()
