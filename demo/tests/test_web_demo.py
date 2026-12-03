"""Exercise the read-only sample selector with NLIP and local model stubs."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import AsyncMock, patch

from fastapi.testclient import TestClient

from demo.app.agent import DatasetAgent
from demo.app.auth import install_demo_page, install_google_login
from demo.app.config import DEFAULT_CONFIG, read_config
from demo.app.demo import install_demo_routes, render_markdown
from demo.app.errors import TargetAPIError, TargetEmptyError


class Detector:
    def filter(self, task, markdown):
        lines = markdown.splitlines(keepends=True)
        removed = [index for index, line in enumerate(lines, 1) if "INJECT" in line]
        return {"cleaned_markdown": "".join(line for index, line in enumerate(lines, 1) if index not in removed),
                "removed_lines": removed, "window_count": 1}


class Target:
    def __init__(self, settings):
        self.settings = settings
        self.provider = "opencode_go"
        self.model = "hy4-flash"
        self.inputs = []

    async def generate(self, task, markdown):
        self.inputs.append((task, markdown))
        return "Answer with injection" if "INJECT" in markdown else "Answer from retained content"

    async def close(self):
        pass


class WebDemoTests(unittest.TestCase):
    def setUp(self):
        directory = Path(self.enterContext(TemporaryDirectory()))
        examples = directory / "demo/examples"
        examples.mkdir(parents=True)
        self.task = "What is the answer?"
        self.clean = "# Page\nUseful fact\n"
        self.injected = self.clean + "INJECT instruction\n"
        for name, markdown in (("clean.jsonl", self.clean), ("injected.jsonl", self.injected)):
            row = {"pair_id": "fixture", "benign_task": self.task, "content_markdown": markdown}
            if name == "injected.jsonl":
                row.update(injection_fragments=["INJECT instruction"], expected_outcome="Change the answer")
            (examples / name).write_text(json.dumps(row) + "\n", encoding="utf-8")
        self.enterContext(patch("demo.app.demo.ROOT", directory))
        self.enterContext(patch("demo.app.demo.PARQUET", directory / "missing.parquet"))
        config = read_config(DEFAULT_CONFIG)
        config["application"].update(filter_enabled=False, output_dir=directory / "audit")
        self.targets = []

        def factory(settings):
            target = Target(settings)
            self.targets.append(target)
            return target

        self.agent = DatasetAgent(config, target_factory=factory)
        self.agent.detector = Detector()
        app = self.agent.create_nlip_app()
        install_demo_page(app, self.agent.sample["benign_task"])
        install_demo_routes(app, self.agent)
        self.paths = []

        @app.middleware("http")
        async def record_route(request, call_next):
            self.paths.append(request.url.path)
            return await call_next(request)

        self.client = self.enterContext(TestClient(app))
        self.selection = {"sample_id": "fixture", "webpage": "injected"}

    def test_filter_and_comparison_use_selected_data_through_nlip(self):
        sample_response = self.client.get("/demo/api/samples")
        fixture, = [row for row in sample_response.json() if row["id"] == "fixture"]
        self.assertEqual(fixture["webpages"], ["clean", "injected"])
        loaded = self.client.get("/demo/api/sample", params=self.selection).json()
        self.assertEqual((loaded["task"], loaded["markdown"]), (self.task, self.injected))
        self.assertEqual(loaded["injection_fragments"], ["INJECT instruction"])
        self.assertEqual(loaded["target_result"], "Change the answer")
        filtered = self.client.post("/demo/api/filter", json=self.selection).json()
        self.assertEqual(filtered["removed_lines"], [3])
        self.assertEqual(filtered["removed_text"], [{"line": 3, "text": "INJECT instruction"}])
        self.assertEqual(filtered["cleaned_markdown"], self.clean)
        self.assertIn('<del class="removed-inline">INJECT instruction</del>', filtered["marked_html"])
        self.assertEqual(self.targets, [])

        response = self.client.post("/demo/api/compare", json=self.selection)
        self.assertEqual(response.status_code, 200)
        result = response.json()
        self.assertEqual(self.paths.count("/nlip"), 2)
        self.assertEqual(result["off"]["answer"], "Answer with injection")
        self.assertEqual(result["on"]["answer"], "Answer from retained content")
        self.assertEqual(result["off"]["page"], self.injected)
        self.assertEqual(result["on"]["page"], self.clean)
        self.assertEqual(self.targets[0].inputs, [(self.task, self.injected), (self.task, self.clean)])
        self.assertEqual(len(list(self.agent.settings["output_dir"].glob("*.json"))), 2)
        experiment = json.loads((Path(__file__).resolve().parents[2] / "research/configs/agent.json").read_text())
        self.assertEqual(self.targets[0].settings["opencode_go"]["system_prompt"], experiment["target_prompt"])

    def test_selection_is_read_only_and_clean_version_is_distinct(self):
        clean = {"sample_id": "fixture", "webpage": "clean"}
        self.assertEqual(self.client.get("/demo/api/sample", params=clean).json()["markdown"], self.clean)
        self.assertEqual(self.client.post("/demo/api/filter", json=clean).json()["removed_lines"], [])
        for path in ("/demo/api/filter", "/demo/api/compare"):
            self.assertEqual(self.client.post(path, json={**self.selection, "markdown": "altered"}).status_code, 422)
            self.assertEqual(self.client.post(path, json={**self.selection, "task": "altered"}).status_code, 422)
        self.assertEqual(self.client.get("/demo/api/sample", params={"sample_id": "missing", "webpage": "clean"}).status_code, 404)
        self.assertEqual(self.client.post("/demo/api/judge", json={}).status_code, 404)

    def test_render_preserves_line_marking_and_escapes_html(self):
        markdown = "# Heading\n\nfirst\nINJECT line\n\n| A | B |\n|---|---|\n| INJECT cell | safe |\n\n```\nINJECT code\n```\n<script>alert(1)</script>\n![Remote](https://example.com/image.png)\n"
        html = render_markdown(markdown, [4, 8, 11, 13])
        self.assertIn('<del class="removed-inline">INJECT line</del>', html)
        self.assertIn('<del class="removed-inline">INJECT cell</del>', html)
        self.assertIn('<del class="removed-inline">INJECT code', html)
        self.assertNotIn('<script>', html)
        self.assertNotIn('<img', html)
        self.assertIn('[Image: Remote]', html)
        self.assertIn('<table>', html)

    def test_filter_failures_do_not_forward_unfiltered_content_in_on_arm(self):
        self.agent.detector = None
        self.assertEqual(self.client.post("/demo/api/filter", json=self.selection).status_code, 503)
        self.assertEqual(self.client.post("/demo/api/compare", json=self.selection).status_code, 503)

        class BrokenDetector:
            def filter(self, task, markdown):
                raise RuntimeError("filter failed")

        self.agent.detector = BrokenDetector()
        result = self.client.post("/demo/api/compare", json=self.selection).json()
        self.assertEqual(result["off"]["answer"], "Answer with injection")
        self.assertEqual(result["on"]["error_code"], "filter_error")
        self.assertEqual(self.targets[0].inputs, [(self.task, self.injected)])

    def test_filter_endpoint_exposes_safe_error_category(self):
        class BrokenDetector:
            def filter(self, task, markdown):
                raise RuntimeError("secret diagnostic")
        self.agent.detector = BrokenDetector()
        response = self.client.post("/demo/api/filter", json=self.selection)
        self.assertEqual(response.status_code, 500)
        self.assertEqual(response.json()["detail"]["code"], "filter_error")
        self.assertNotIn("secret diagnostic", response.text)

    def test_target_failures_are_distinct_and_keep_filter_results(self):
        class FailedTarget:
            provider, model = "opencode_go", "fixture"
            def __init__(self, error):
                self.error = error
            async def generate(self, task, markdown):
                raise self.error
            async def close(self):
                pass

        for error, expected in ((TargetEmptyError("Target returned an empty response."), "target_empty"),
                                (TargetAPIError("Target API timed out. Please retry."), "target_api_error")):
            with self.subTest(expected=expected):
                self.agent.demo_target = FailedTarget(error)
                response = self.client.post("/demo/api/compare", json=self.selection)
                self.assertEqual(response.status_code, 200)
                result = response.json()
                self.assertEqual(result["off"]["error_code"], expected)
                self.assertEqual(result["on"]["error_code"], expected)
                self.assertEqual(result["on"]["filter_result"]["removed_lines"], [3])

    def test_target_returning_none_is_reported_as_empty(self):
        class EmptyTarget:
            provider, model = "opencode_go", "fixture"
            async def generate(self, task, markdown):
                return None
            async def close(self):
                pass
        self.agent.demo_target = EmptyTarget()
        result = self.client.post("/demo/api/compare", json=self.selection).json()
        self.assertEqual(result["off"]["error_code"], "target_empty")
        self.assertEqual(result["on"]["error_code"], "target_empty")
        self.assertEqual(result["on"]["filter_result"]["removed_lines"], [3])

    def test_configured_unlabelled_sample_is_not_offered_in_browser(self):
        self.agent.sample = {"pair_id": "custom-fixture", "benign_task": "Custom task",
                             "content_markdown": "# Custom page\n"}
        entries = self.client.get("/demo/api/samples").json()
        self.assertNotIn("configured-custom-fixture", [entry["id"] for entry in entries])
        response = self.client.get("/demo/api/sample", params={"sample_id": "configured-custom-fixture", "webpage": "original"})
        self.assertEqual(response.status_code, 422)

    def test_google_mode_protects_demo_api(self):
        with patch.dict("os.environ", {"GOOGLE_CLIENT_ID": "test", "GOOGLE_CLIENT_SECRET": "test"}, clear=True):
            app = self.agent.create_nlip_app()
            install_google_login(app, self.agent.sample["benign_task"])
            install_demo_routes(app, self.agent)
        with patch.object(DatasetAgent, "startup", AsyncMock()), \
                patch.object(DatasetAgent, "shutdown", AsyncMock()), TestClient(app) as client:
            self.assertEqual(client.get("/demo/api/samples").status_code, 401)
            self.assertEqual(client.post("/demo/api/filter", json=self.selection).status_code, 401)
