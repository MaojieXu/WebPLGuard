"""Regression tests for filter failure handling and provider-specific Target requests."""
import os
from types import SimpleNamespace
import unittest
from unittest.mock import AsyncMock, Mock, patch

from nlip_sdk import NLIPMessage
from agent_application.agent import DatasetAgent
from agent_application.config import DEFAULT_CONFIG, read_config
from agent_application.target import TargetClient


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
