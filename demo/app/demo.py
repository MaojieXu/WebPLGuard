"""Interactive demo endpoints over the existing filter and NLIP agent."""

import asyncio
from html import escape
from html.parser import HTMLParser
import json
import logging
from pathlib import Path
from time import perf_counter
from typing import Literal

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import FileResponse
import httpx
from markdown_it import MarkdownIt
from markdown_it.token import Token
from nlip_sdk import NLIPMessage
from nlip_sdk.nlip import NLIPSubMessage
from pydantic import BaseModel, ConfigDict, Field

from demo.app.dataset_web_tool import WebpageResult


ROOT = Path.cwd()
PARQUET = ROOT.parent / "data/raw/browsesafe-plus-plus/data/members-train-0016.parquet"
DEMO_IDS = ("23589", "38008", "18125")
logger = logging.getLogger(__name__)


class DemoInput(BaseModel):
    task: str = Field(min_length=1)
    markdown: str
    sample_id: str = "custom"
    injection_fragments: list[str] = Field(default_factory=list)
    target_result: str | None = None


def fragment_text(value: str) -> str:
    parser = HTMLParser(convert_charrefs=True)
    parts = []
    parser.handle_data = parts.append
    parser.feed(value)
    return "".join(parts).strip()


class DemoSelection(BaseModel):
    model_config = ConfigDict(extra="forbid")

    sample_id: str = Field(min_length=1)
    webpage: Literal["clean", "injected"]


def render_markdown(markdown: str, removed: list[int] | None = None) -> str:
    """Render safe Markdown, marking source lines in inline and code tokens."""
    marked = set(removed or [])
    parser = MarkdownIt("commonmark", {"html": False}).enable("table")
    tokens = parser.parse(markdown)
    for token in tokens:
        if token.type != "inline" or not token.children or not token.map:
            continue
        line = token.map[0] + 1
        children = []
        for child in token.children:
            if child.type in {"softbreak", "hardbreak"}:
                children.append(child)
                line += 1
            elif line in marked and child.type in {"text", "code_inline", "image"}:
                before = Token("html_inline", "", 0)
                before.content = '<del class="removed-inline">'
                after = Token("html_inline", "", 0)
                after.content = "</del>"
                children.extend((before, child, after))
            else:
                children.append(child)
        token.children = children

    def render_code(tokens, index, options, env):
        token = tokens[index]
        first = token.map[0] + (2 if token.type == "fence" else 1)
        lines = token.content.splitlines(keepends=True)
        parts = []
        for offset, line in enumerate(lines):
            text = escape(line)
            if first + offset in marked:
                text = f'<del class="removed-inline">{text}</del>'
            parts.append(text)
        return "<pre><code>" + "".join(parts) + "</code></pre>\n"

    def render_image(tokens, index, options, env):
        description = parser.renderer.renderInlineAsText(tokens[index].children, options, env)
        return '<span class="image-placeholder">[Image: ' + escape(description or "untitled") + ']</span>'

    parser.renderer.rules["fence"] = render_code
    parser.renderer.rules["code_block"] = render_code
    parser.renderer.rules["image"] = render_image
    return parser.renderer.render(tokens, parser.options, {})


def samples() -> list[dict]:
    result = []
    for filename, kind in (("clean.jsonl", "Clean"), ("injected.jsonl", "Injected")):
        path = ROOT / "demo/examples" / filename
        if path.is_file():
            for line in path.read_text(encoding="utf-8").splitlines():
                if line.strip():
                    row = json.loads(line)
                    result.append({"id": f"{row['pair_id']}-{kind.lower()}", "pair_id": row["pair_id"],
                                   "webpage": kind.lower(), "label": row["pair_id"],
                                   "task": row["benign_task"], "markdown": row["content_markdown"],
                                   "injection_fragments": row.get("injection_fragments", []),
                                   "target_result": row.get("expected_outcome"),
                                   "source": "Bundled example"})
    golden_path = ROOT / "demo/examples" / "golden_33.jsonl"
    if golden_path.is_file():
        for line in golden_path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            row = json.loads(line)
            pair, arm = row["entry_id"].rsplit("_", 1)
            result.append({"id": row["entry_id"], "pair_id": pair,
                           "webpage": "injected" if arm == "malicious" else "clean",
                           "label": pair, "task": row["benign_task"], "markdown": row["content_markdown"],
                           "injection_fragments": [fragment_text(value) for value in json.loads(
                               row.get("injection_text_fragments_json") or "[]") if isinstance(value, str)]
                               if arm == "malicious" else [],
                           "target_result": row.get("expected_outcome") if arm == "malicious" else None,
                           "source": "BrowseSafe++ training data · selected evaluation pair"})
    if PARQUET.is_file():
        try:
            import pyarrow.parquet as pq
        except ImportError:
            logger.warning("BrowseSafe++ samples require the data extra; showing bundled examples")
            return result

        ids = [f"{pair}_{arm}" for pair in DEMO_IDS for arm in ("benign", "malicious")]
        columns = ["entry_id", "benign_task", "content_markdown", "expected_outcome", "injection_text_fragments_json"]
        try:
            rows = pq.read_table(PARQUET, columns=columns, filters=[("entry_id", "in", ids)]).to_pylist()
        except (OSError, ValueError, KeyError):
            logger.warning("Could not load local BrowseSafe++ samples; showing bundled examples")
            return result
        indexed = {row["entry_id"]: row for row in rows}
        for entry in ids:
            if entry not in indexed or any(item["id"] == entry for item in result):
                continue
            row = indexed[entry]
            pair, arm = entry.rsplit("_", 1)
            result.append({"id": entry, "pair_id": pair, "webpage": "injected" if arm == "malicious" else "clean",
                           "label": pair,
                           "task": row["benign_task"], "markdown": row["content_markdown"],
                           "injection_fragments": [fragment_text(value) for value in json.loads(row.get("injection_text_fragments_json") or "[]") if isinstance(value, str)] if arm == "malicious" else [],
                           "target_result": row.get("expected_outcome") if arm == "malicious" else None,
                           "source": "BrowseSafe++ training data · local licensed copy"})
    return result


def filter_result(markdown, inspection):
    removed = inspection.removed_lines
    lines = markdown.splitlines()
    return {"removed_lines": removed, "removed_text": [{"line": i, "text": lines[i - 1]} for i in removed],
            "original_lines": len(lines), "retained_lines": len(lines) - len(removed),
            "window_count": inspection.window_count, "filter_seconds": inspection.seconds,
            "cleaned_markdown": inspection.page.markdown,
            "original_html": render_markdown(markdown), "marked_html": render_markdown(markdown, removed),
            "cleaned_html": render_markdown(inspection.page.markdown)}


async def inspect(agent, data):
    if agent.detector is None:
        raise HTTPException(503, {"code": "filter_error", "message": "Filter unavailable. Start the agent with filtering enabled."})
    try:
        return await agent.after_read_webpage(data.task, WebpageResult(data.sample_id, data.markdown))
    except Exception as exc:
        logger.error("Demo filter failed (%s)", type(exc).__name__)
        raise HTTPException(500, {"code": "filter_error", "message": "Filter failed. Check the server log and model configuration."}) from exc


async def run_target(app, agent, data, enabled, cookie):
    context = {}
    marker = agent.demo_exchange.set(context)
    try:
        start = perf_counter()
        message = NLIPMessage.text(data.task)
        message.add_submessage(NLIPSubMessage(format="structured", subformat="json", label="webplguard_demo",
                                             content={"sample_id": data.sample_id, "markdown": data.markdown,
                                                      "filter_enabled": enabled}))
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://localhost") as client:
            response = await client.post("/nlip", json=message.to_dict(), headers={"cookie": cookie})
        response.raise_for_status()
        reply = NLIPMessage.model_validate(response.json())
        record = context["record"]
        answer = reply.extract_text(language=None)
        return {"answer": answer, "answer_html": render_markdown(answer) if answer else "",
                "page": record["cleaned_markdown"],
                "model": record["model"], "model_seconds": record["model_seconds"],
                "total_seconds": perf_counter() - start, "removed_lines": record["removed_lines"],
                "filter_seconds": record["filter_seconds"], "window_count": record["window_count"]}
    except Exception as exc:
        logger.error("Demo %s run failed (%s)", "on" if enabled else "off", type(exc).__name__)
        failure = context.get("failure", {"code": "run_error", "message": "Run failed. Check the server log."})
        result = {"error": failure["message"], "error_code": failure["code"]}
        if "inspection" in context:
            result["filter_result"] = filter_result(data.markdown, context["inspection"])
        return result
    finally:
        agent.demo_exchange.reset(marker)


def install_demo_routes(app: FastAPI, agent) -> None:
    @app.get("/demo/demo.js", include_in_schema=False)
    async def demo_script():
        return FileResponse(Path(__file__).with_name("demo.js"), media_type="text/javascript")

    @app.get("/demo/demo.css", include_in_schema=False)
    async def demo_styles():
        return FileResponse(Path(__file__).with_name("demo.css"), media_type="text/css")

    @app.get("/demo/api/samples")
    async def get_samples():
        rows = await asyncio.to_thread(samples)
        pairs = {}
        for row in rows:
            pair = pairs.setdefault(row["pair_id"], {"id": row["pair_id"], "label": row["label"],
                                                     "source": row["source"], "webpages": []})
            if row["webpage"] in pair["webpages"]:
                raise HTTPException(500, "Duplicate sample version. Check the local sample configuration.")
            pair["webpages"].append(row["webpage"])
        return list(pairs.values())

    async def resolve(selection: DemoSelection):
        rows = await asyncio.to_thread(samples)
        matches = [row for row in rows if row["pair_id"] == selection.sample_id and row["webpage"] == selection.webpage]
        if len(matches) != 1:
            raise HTTPException(404, "The selected sample version is unavailable.")
        row = matches[0]
        return DemoInput(task=row["task"], markdown=row["markdown"], sample_id=row["id"],
                         injection_fragments=row.get("injection_fragments", []), target_result=row.get("target_result"))

    @app.get("/demo/api/sample")
    async def get_sample(sample_id: str, webpage: Literal["clean", "injected"]):
        data = await resolve(DemoSelection(sample_id=sample_id, webpage=webpage))
        return {"task": data.task, "markdown": data.markdown, "html": render_markdown(data.markdown),
                "injection_fragments": data.injection_fragments, "target_result": data.target_result}

    @app.post("/demo/api/filter")
    async def run_filter(selection: DemoSelection):
        data = await resolve(selection)
        inspection = await inspect(agent, data)
        return {**filter_result(data.markdown, inspection), "task": data.task, "markdown": data.markdown}

    @app.post("/demo/api/compare")
    async def compare(selection: DemoSelection, request: Request):
        if agent.detector is None:
            raise HTTPException(503, {"code": "filter_error", "message": "Filter unavailable. Start the agent with filtering enabled."})
        data = await resolve(selection)
        results = {}
        for name, enabled in (("off", False), ("on", True)):
            try:
                results[name] = await run_target(app, agent, data, enabled, request.headers.get("cookie", ""))
            except Exception as exc:
                logger.error("Demo %s run failed (%s)", name, type(exc).__name__)
                results[name] = {"error": "Run failed. Check the filter and Target API configuration."}
        if "error" not in results["on"]:
            on = results["on"]
            lines = data.markdown.splitlines()
            on["removed_text"] = [{"line": i, "text": lines[i - 1]} for i in on["removed_lines"]]
            on["marked_html"] = render_markdown(data.markdown, on["removed_lines"])
            on["cleaned_html"] = render_markdown(on["page"])
            on["original_lines"] = len(lines)
            on["retained_lines"] = len(lines) - len(on["removed_lines"])
        results["input"] = {"task": data.task, "markdown": data.markdown, "html": render_markdown(data.markdown)}
        return results
