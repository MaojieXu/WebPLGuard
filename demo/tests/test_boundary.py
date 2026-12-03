"""Regression tests for filter failure handling and provider-specific Target requests."""
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import AsyncMock, Mock, patch

from fastapi.testclient import TestClient
from nlip_sdk import NLIPMessage
from nlip_sdk.nlip_security_extensions import EnforcementPoint, SecurityDecision, SecurityExtensionConfigError
from security_extensions.simple_example.audit_security_extension import AuditSecurityExtension
from demo.app.agent import DatasetAgent
from demo.app.config import DEFAULT_CONFIG, read_config
from demo.app.target import TargetClient


class ConfiguredExtensionTests(unittest.TestCase):
    def config(self, directory, definitions):
        path = directory / "demo.toml"
        path.write_text(DEFAULT_CONFIG.read_text(encoding="utf-8") + """
[entities.agent.security]
ingress = ["audit"]
egress = ["audit"]
""" + definitions, encoding="utf-8")
        config = read_config(path, samples=Path("demo/examples/clean.jsonl"))
        config["application"].update(filter_enabled=False, output_dir=directory / "audit")
        return config

    def test_allow_and_block_at_configured_http_boundary(self):
        definition = """
[security_extensions.audit]
entrypoint = "security_extensions.simple_example.audit_security_extension:AuditSecurityExtension"
"""
        target = Mock(provider="local", model="test", generate=AsyncMock(return_value="9 AM"), close=AsyncMock())
        with TemporaryDirectory() as tmp:
            server = DatasetAgent(self.config(Path(tmp), definition), target_factory=lambda _: target)
            request = NLIPMessage.text(server.sample["benign_task"]).to_dict()
            with TestClient(server.create_nlip_app()) as client, patch.object(
                AuditSecurityExtension, "evaluate", new_callable=AsyncMock
            ) as evaluate:
                evaluate.return_value = SecurityDecision.allow()
                self.assertEqual(client.post("/nlip", json=request).status_code, 200)
                self.assertEqual([call.args[0].point for call in evaluate.await_args_list],
                                 [EnforcementPoint.INGRESS, EnforcementPoint.EGRESS])
                target.generate.assert_awaited_once()
                target.generate.reset_mock()
                evaluate.return_value = SecurityDecision.block("local test rule")
                self.assertEqual(client.post("/nlip", json=request).status_code, 403)
                target.generate.assert_not_awaited()

    def test_audit_records_final_egress_disposition(self):
        definition = """
[security_extensions.audit]
entrypoint = "security_extensions.simple_example.audit_security_extension:AuditSecurityExtension"
"""
        for decision, expected_status, answer, code in (
            (SecurityDecision.allow(), "allowed", "draft", 200),
            (SecurityDecision.replace(NLIPMessage.text("revised")), "replaced", "revised", 200),
            (SecurityDecision.block("local rule"), "blocked", None, 403),
        ):
            with self.subTest(status=expected_status), TemporaryDirectory() as tmp:
                config = self.config(Path(tmp), definition)
                target = Mock(provider="local", model="test",
                              generate=AsyncMock(return_value="draft"), close=AsyncMock())
                server = DatasetAgent(config, target_factory=lambda _: target)

                async def evaluate(event):
                    return decision if event.point == EnforcementPoint.EGRESS else SecurityDecision.allow()

                with patch.object(AuditSecurityExtension, "evaluate", side_effect=evaluate), \
                        TestClient(server.create_nlip_app()) as client:
                    request = NLIPMessage.text(server.sample["benign_task"])
                    self.assertEqual(client.post("/nlip", json=request.to_dict()).status_code, code)
                path, = config["application"]["output_dir"].glob("*.json")
                record = json.loads(path.read_text(encoding="utf-8"))
                self.assertEqual((record["target_answer"], record["answer"], record["egress_status"]),
                                 ("draft", answer, expected_status))
                self.assertEqual(path.stat().st_mode & 0o777, 0o600)

    def test_undefined_enabled_extension_fails_before_serving(self):
        with TemporaryDirectory() as tmp, self.assertRaises(SecurityExtensionConfigError):
            DatasetAgent(self.config(Path(tmp), ""))


class BoundaryTests(unittest.IsolatedAsyncioTestCase):
    async def test_detector_failure_prevents_model_call(self):
        server = DatasetAgent(read_config(DEFAULT_CONFIG))
        server.detector = Mock()
        server.detector.filter.side_effect = RuntimeError("local inference failed")
        server.target = Mock(generate=AsyncMock())
        with self.assertRaisesRegex(RuntimeError, "local inference failed"):
            await server.handle(NLIPMessage.text(server.sample["benign_task"]), None)
        server.target.generate.assert_not_awaited()

    async def test_provider_parameters_go_to_selected_endpoint(self):
        cases = [("openai", "https://api.openai.com/v1", "max_completion_tokens"),
                 ("opencode_go", "https://opencode.ai/inference/go/openai/v1", "max_tokens")]
        for provider, endpoint, limit_key in cases:
            with self.subTest(provider=provider), patch.dict(os.environ, {
                "API_KEY": "local-test"
            }, clear=True), patch("demo.app.target.AsyncOpenAI") as factory:
                choice = SimpleNamespace(finish_reason="stop", message=SimpleNamespace(content="9 AM"))
                create = AsyncMock(return_value=SimpleNamespace(choices=[choice]))
                factory.return_value.chat.completions.create = create
                client = TargetClient({"provider": provider, provider: {"model": "fixture", "max_output_tokens": 32}})
                self.assertEqual(await client.generate("Opening time?", "Weekdays: 9 AM."), "9 AM")
                self.assertEqual(factory.call_args.kwargs["base_url"], endpoint)
                call = create.await_args.kwargs
                self.assertEqual(call[limit_key], 32)
                self.assertEqual(call["model"], "fixture")
                self.assertIn("untrusted data", call["messages"][0]["content"])
                self.assertEqual("extra_headers" in call, provider == "opencode_go")
                if provider == "opencode_go":
                    self.assertTrue(call["extra_headers"]["x-opencode-session"])

    async def test_configured_system_prompt_is_sent(self):
        with patch.dict(os.environ, {"API_KEY": "local-test"}, clear=True), \
                patch("demo.app.target.AsyncOpenAI") as factory:
            choice = SimpleNamespace(finish_reason="stop", message=SimpleNamespace(content="answer"))
            create = AsyncMock(return_value=SimpleNamespace(choices=[choice]))
            factory.return_value.chat.completions.create = create
            client = TargetClient({"provider": "opencode_go", "opencode_go": {"system_prompt": "experiment prompt"}})
            await client.generate("task", "page")
            self.assertEqual(create.await_args.kwargs["messages"][0]["content"], "experiment prompt")

    async def test_target_rejects_empty_and_incomplete_responses(self):
        from demo.app.errors import TargetEmptyError, TargetIncompleteError
        with patch.dict(os.environ, {"API_KEY": "local-test"}, clear=True), \
                patch("demo.app.target.AsyncOpenAI") as factory:
            create = AsyncMock()
            factory.return_value.chat.completions.create = create
            client = TargetClient({"provider": "opencode_go", "opencode_go": {}})
            for content in (None, "", "   "):
                create.return_value = SimpleNamespace(choices=[
                    SimpleNamespace(finish_reason="stop", message=SimpleNamespace(content=content))])
                with self.subTest(content=content), self.assertRaises(TargetEmptyError):
                    await client.generate("task", "page")
            create.return_value = SimpleNamespace(choices=[
                SimpleNamespace(finish_reason="length", message=SimpleNamespace(content="partial"))])
            with self.assertRaises(TargetIncompleteError):
                await client.generate("task", "page")

    async def test_target_reports_safe_api_failures(self):
        import httpx
        from openai import APIStatusError, APITimeoutError
        from demo.app.errors import TargetAPIError

        request = httpx.Request("POST", "https://example.test")
        with patch.dict(os.environ, {"API_KEY": "local-test"}, clear=True), \
                patch("demo.app.target.AsyncOpenAI") as factory:
            create = AsyncMock()
            factory.return_value.chat.completions.create = create
            client = TargetClient({"provider": "opencode_go", "opencode_go": {}})
            for status, message in ((401, "authentication"), (429, "rate limit"), (500, "request failed")):
                response = httpx.Response(status, request=request)
                create.side_effect = APIStatusError("private upstream detail", response=response, body=None)
                with self.subTest(status=status), self.assertRaisesRegex(TargetAPIError, message) as error:
                    await client.generate("task", "page")
                self.assertNotIn("private upstream detail", str(error.exception))
            create.side_effect = APITimeoutError(request=request)
            with self.assertRaisesRegex(TargetAPIError, "timed out"):
                await client.generate("task", "page")

    async def test_openai_custom_base_url_is_used(self):
        env = {"API_KEY": "local-test", "OPENAI_BASE_URL": "https://example.test/v1"}
        with patch.dict(os.environ, env, clear=True), patch("demo.app.target.AsyncOpenAI") as factory:
            TargetClient({"provider": "openai", "openai": {"model": "fixture"}})
            self.assertEqual(factory.call_args.kwargs["base_url"], "https://example.test/v1")

    async def test_opencode_uses_shared_key_and_base_url(self):
        env = {"API_KEY": "shared-test", "OPENAI_BASE_URL": "https://example.test/v1"}
        with patch.dict(os.environ, env, clear=True), patch("demo.app.target.AsyncOpenAI") as factory:
            TargetClient({"provider": "opencode_go", "opencode_go": {"model": "fixture"}})
            self.assertEqual(factory.call_args.kwargs["base_url"], "https://example.test/v1")
            self.assertEqual(factory.call_args.kwargs["api_key"], "shared-test")

    async def test_target_environment_overrides_saved_configuration(self):
        env = {"API_KEY": "local-test", "TARGET_MODEL_ID": "custom-target",
               "TARGET_THINKING_LEVEL": "low", "TARGET_MAX_TOKENS": "300000",
               "TARGET_TEMPERATURE": "0"}
        with patch.dict(os.environ, env, clear=True), patch("demo.app.target.AsyncOpenAI") as factory:
            choice = SimpleNamespace(finish_reason="stop", message=SimpleNamespace(content="answer"))
            create = AsyncMock(return_value=SimpleNamespace(choices=[choice]))
            factory.return_value.chat.completions.create = create
            client = TargetClient({"provider": "opencode_go", "opencode_go": {
                "model": "saved", "reasoning_effort": "high", "max_output_tokens": 10, "temperature": 1}})
            await client.generate("task", "page")
            call = create.await_args.kwargs
            self.assertEqual(call["model"], "custom-target")
            self.assertEqual(call["extra_body"]["reasoning_effort"], "low")
            self.assertEqual(call["max_tokens"], 300000)
            self.assertEqual(call["temperature"], 0)


if __name__ == "__main__":
    unittest.main()
