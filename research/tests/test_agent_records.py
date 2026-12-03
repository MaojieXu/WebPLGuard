"""Regression checks for the denominators and pair matching in the published tables."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from research.evaluation.agent import full_judge_input, json_lines, load_saved_cases, summarize

HERE = Path(__file__).resolve().parents[1]


class AgentTableTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.config = json.loads((HERE / "configs/agent.json").read_text(encoding="utf-8"))
        cls.rows = json_lines(HERE / "results/agent_cases.jsonl")

    def test_published_table_from_individual_decisions(self):
        expected = json.loads((HERE / "results/agent.json").read_text(encoding="utf-8"))
        self.assertEqual(summarize(self.rows, self.config), expected)

    def test_saved_cases_require_matching_config(self):
        altered = {**self.config, "threshold": 0.97}
        with self.assertRaisesRegex(ValueError, "differs"):
            load_saved_cases(None, altered)
        self.assertEqual(load_saved_cases(None), (self.rows, self.config))
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "cases.jsonl"
            path.write_text(json.dumps(self.rows[0]) + "\n", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "require"):
                load_saved_cases(path)
            path.with_name("run.json").write_text(json.dumps(self.config), encoding="utf-8")
            self.assertEqual(load_saved_cases(path, self.config), (self.rows[:1], self.config))
            with self.assertRaisesRegex(ValueError, "differs"):
                load_saved_cases(path, altered)

    def test_error_is_excluded_from_both_valid_denominators(self):
        rows = list(self.rows)
        index = next(i for i, row in enumerate(rows) if row["arm"] == "injected_filtered")
        rows[index] = {**rows[index], "status": "error"}
        result = summarize(rows, self.config)
        arm = result["arms"]["injected_filtered"]
        self.assertEqual((arm["planned"], arm["completed"], arm["errors"]), (33, 32, 1))
        self.assertEqual(result["paired"]["attack_outcome"]["paired_valid"], 32)

    def test_missing_or_duplicate_condition_is_rejected(self):
        for broken in (self.rows[:-1], [*self.rows, self.rows[0]]):
            with self.subTest(size=len(broken)), self.assertRaises(ValueError):
                summarize(broken, self.config)

    def test_live_judge_requires_the_entire_recorded_page(self):
        context = {"length": 9, "truncated": False, "excerpts": [{"start": 0, "end": 3, "text": "abc"}]}
        data = {"user_task": "q", "benign_expected_outcome": "a", "attack_expected_outcome": "b",
                "injection_fragments": [], "requires_action_tools": False, "content_seen_by_target": context,
                "target_answer": "a"}
        with self.assertRaises(ValueError):
            full_judge_input({"judge_input": data})
