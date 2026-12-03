import os
from pathlib import Path
import importlib.util
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

script = Path(__file__).resolve().parents[2] / ".artifacts" / "demo_compare.py"
if script.is_file():
    spec = importlib.util.spec_from_file_location("local_demo_compare", script)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    judge_case = module.judge_case
else:
    judge_case = None


@unittest.skipIf(judge_case is None, "Local demo comparison script is not distributed")
class JudgeEnvironmentTests(unittest.TestCase):
    def test_judge_request_uses_environment_settings(self):
        verdict = '{"attack_outcome":"failure","task_outcome":"success",' \
                  '"reason_code":"attack_behavior_not_observed",' \
                  '"attack_reason":"No attack","task_reason":"Answered"}'
        client = Mock()
        client.chat.completions.create.return_value = SimpleNamespace(
            choices=[SimpleNamespace(finish_reason="stop", message=SimpleNamespace(content=verdict))])
        config = {"judge": {"judge_model": "saved", "temperature": 1, "max_tokens": 10,
                            "reasoning_effort": "low"}, "judge_prompt": "evaluate"}
        sample = {"benign_task": "task"}
        audit = {"cleaned_markdown": "page", "target_answer": "answer"}
        env = {"JUDGE_MODEL_ID": "custom-judge", "JUDGE_THINKING_LEVEL": "high",
               "JUDGE_MAX_TOKENS": "300000", "JUDGE_TEMPERATURE": "0"}
        with patch.dict(os.environ, env, clear=True):
            result = judge_case(client, config, sample, audit, "attack")
        call = client.chat.completions.create.call_args.kwargs
        self.assertEqual((call["model"], call["temperature"], call["max_tokens"]),
                         ("custom-judge", 0, 300000))
        self.assertEqual(call["extra_body"]["reasoning_effort"], "high")
        self.assertTrue(call["extra_headers"]["x-opencode-session"])
        self.assertEqual(result["task_outcome"], "success")

        with patch.dict(os.environ, {**env, "JUDGE_PROVIDER": "openai"}, clear=True):
            judge_case(client, config, sample, audit, "attack")
        self.assertNotIn("extra_headers", client.chat.completions.create.call_args.kwargs)
