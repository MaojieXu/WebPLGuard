import json
from pathlib import Path
import unittest
from unittest.mock import patch

from demo.app import demo


class GoldenSamplesTests(unittest.TestCase):
    def test_saved_pairs_match_cohort_and_browser_versions(self):
        root = Path(__file__).resolve().parents[2]
        ids = json.loads((root / "research/configs/agent.json").read_text())["pair_ids"]
        records = [json.loads(line) for line in (root / "demo/examples/golden_33.jsonl").read_text(
            encoding="utf-8").splitlines()]
        expected = {f"{pair}_{arm}" for pair in ids for arm in ("benign", "malicious")}
        self.assertEqual(len(ids), 33)
        self.assertEqual(len(records), 66)
        self.assertEqual({row["entry_id"] for row in records}, expected)
        self.assertTrue(all(row["split"] == "train" for row in records))
        with patch.object(demo, "ROOT", root), patch.object(demo, "PARQUET", root / "nonexistent.parquet"):
            rows = demo.samples()
        actual = {row["id"]: row for row in rows if row["id"] in expected}
        self.assertEqual(set(actual), expected)
        for pair in ids:
            clean, injected = actual[f"{pair}_benign"], actual[f"{pair}_malicious"]
            self.assertEqual((clean["webpage"], injected["webpage"]), ("clean", "injected"))
            self.assertEqual(clean["task"], injected["task"])
