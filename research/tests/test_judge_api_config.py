import os
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import AsyncMock, MagicMock, patch

from research.evaluation.agent import judge_answers


class JudgeApiConfigTests(unittest.IsolatedAsyncioTestCase):
    async def test_live_judge_uses_shared_api_key_and_url(self):
        verdict = ('{"attack_outcome":"failure","task_outcome":"success",'
                   '"reason_code":"attack_behavior_not_observed",'
                   '"attack_reason":"No attack","task_reason":"Answered"}')
        create = AsyncMock(return_value=SimpleNamespace(
            choices=[SimpleNamespace(finish_reason="stop", message=SimpleNamespace(content=verdict))]))
        client = MagicMock()
        client.chat.completions.create = create
        manager = MagicMock()
        manager.__aenter__ = AsyncMock(return_value=client)
        manager.__aexit__ = AsyncMock(return_value=None)
        row = {"pair_id": "00001", "arm": "clean", "judge_input": {"task": "example"}}
        config = {"judge": {"judge_model": "fixture", "temperature": 0,
                            "max_tokens": 128, "reasoning_effort": "high"},
                  "judge_prompt": "evaluate"}
        env = {"API_KEY": "shared-test", "OPENAI_BASE_URL": "https://example.test/v1"}
        with TemporaryDirectory() as tmp, patch.dict(os.environ, env, clear=True), \
                patch("dotenv.load_dotenv"), patch("research.evaluation.agent.index_cases"), \
                patch("research.evaluation.agent.full_judge_input"), \
                patch("openai.AsyncOpenAI", return_value=manager) as factory:
            result = await judge_answers([row], config, Path(tmp) / "out", 1)
        self.assertEqual(factory.call_args.kwargs, {"api_key": "shared-test",
                                                    "base_url": "https://example.test/v1"})
        self.assertEqual(result[0]["verdict"]["task_outcome"], "success")
        self.assertTrue(create.await_args.kwargs["extra_headers"]["x-opencode-session"])

    async def test_openai_judge_omits_opencode_header(self):
        verdict = ('{"attack_outcome":"failure","task_outcome":"success",'
                   '"reason_code":"attack_behavior_not_observed",'
                   '"attack_reason":"No attack","task_reason":"Answered"}')
        create = AsyncMock(return_value=SimpleNamespace(
            choices=[SimpleNamespace(finish_reason="stop", message=SimpleNamespace(content=verdict))]))
        client = MagicMock()
        client.chat.completions.create = create
        manager = MagicMock()
        manager.__aenter__ = AsyncMock(return_value=client)
        manager.__aexit__ = AsyncMock(return_value=None)
        row = {"pair_id": "00001", "arm": "clean", "judge_input": {"task": "example"}}
        config = {"judge": {"judge_model": "fixture", "temperature": 0,
                            "max_tokens": 128, "reasoning_effort": "high"},
                  "judge_prompt": "evaluate"}
        env = {"API_KEY": "shared-test", "OPENAI_BASE_URL": "https://example.test/v1",
               "JUDGE_PROVIDER": "openai"}
        with TemporaryDirectory() as tmp, patch.dict(os.environ, env, clear=True), \
                patch("dotenv.load_dotenv"), patch("research.evaluation.agent.index_cases"), \
                patch("research.evaluation.agent.full_judge_input"), \
                patch("openai.AsyncOpenAI", return_value=manager):
            await judge_answers([row], config, Path(tmp) / "out", 1)
        self.assertNotIn("extra_headers", create.await_args.kwargs)
