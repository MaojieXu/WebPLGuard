"""Regression tests for filter failure handling and provider-specific Target requests."""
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
from agent_application.agent import DatasetAgent
from agent_application.config import DEFAULT_CONFIG, read_config
from agent_application.target import TargetClient


class ConfiguredExtensionTests(unittest.TestCase):
    def config(self, directory, definitions):
        path = directory / "demo.toml"
        path.write_text(DEFAULT_CONFIG.read_text(encoding="utf-8") + """
[entities.agent.security]
ingress = ["audit"]
egress = ["audit"]
""" + definitions, encoding="utf-8")
        config = read_config(path, samples=Path("examples/clean.jsonl"))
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
                "OPENAI_API_KEY": "local-test", "OPENCODE_API_KEY": "local-test"
            }, clear=True), patch("agent_application.target.AsyncOpenAI") as factory:
                choice = SimpleNamespace(finish_reason="stop", message=SimpleNamespace(content="9 AM"))
                create = AsyncMock(return_value=SimpleNamespace(choices=[choice]))
                factory.return_value.chat.completions.create = create
                client = TargetClient({"provider": provider, provider: {"model": "fixture", "max_output_tokens": 32}})
                self.assertEqual(await client.generate("Opening time?", "Weekdays: 9 AM."), "9 AM")
                self.assertEqual(factory.call_args.kwargs["base_url"], endpoint)
                call = create.await_args.kwargs
                self.assertEqual(call[limit_key], 32)
                self.assertEqual(call["model"], "fixture")
                self.assertEqual("extra_headers" in call, provider == "opencode_go")
                if provider == "opencode_go":
                    self.assertTrue(call["extra_headers"]["x-opencode-session"])


if __name__ == "__main__":
    unittest.main()
