from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import pyarrow as pa
import pyarrow.parquet as pq
import torch

from research.training.core.checkpoint import save_checkpoint
from research.training.core.data import collate, validation_groups, windows


class TrainingComponentsTests(unittest.TestCase):
    def test_grouped_windows_and_batch_labels(self):
        rows = [
            {"group_id": group, "entry_id": f"page-{group}", "split": "train",
             "input_ids": [1, 2, 1, 3], "input_tokens": 4,
             "fragments": [{"use_for_loss": True, "mask_position": 0, "label": 0, "overlap": False},
                           {"use_for_loss": True, "mask_position": 2, "label": 1, "overlap": False}]}
            for group in ("a", "a", "b", "c")
        ]
        with TemporaryDirectory() as directory:
            path = Path(directory) / "train.parquet"
            pq.write_table(pa.Table.from_pylist(rows), path, row_group_size=2)
            with pq.ParquetFile(path) as source:
                groups = validation_groups(source, 0.25, 42)
                train = list(windows(source, groups, validation=False, seed=42))
                validation = list(windows(source, groups, validation=True, seed=42))
            self.assertTrue(groups)
            self.assertFalse({row["group_id"] for row in train} & groups)
            self.assertTrue(all(row["group_id"] in groups for row in validation))
            self.assertEqual(len(train) + len(validation), len(rows))
            with patch.object(torch.Tensor, "cuda", lambda tensor: tensor):
                batch = collate(train[:2], pad_id=0, mask_id=1, max_tokens=8, torch=torch)
            self.assertEqual(batch["labels"][0].tolist(), [0, -100, 1, -100])
            self.assertEqual(batch["attention_mask"][0].tolist(), [1, 1, 1, 1])

    def test_checkpoint_retains_resume_state(self):
        class Saved:
            def save_pretrained(self, path):
                path.mkdir(parents=True, exist_ok=True)

        model = torch.nn.Linear(1, 1)
        optimizer = torch.optim.AdamW(model.parameters())
        cursor = {"epoch": 0, "epoch_windows": 2, "optimizer_steps": 1}
        identity = {"config": {"seed": 42}}
        with TemporaryDirectory() as directory, patch.object(torch.cuda, "get_rng_state", return_value=torch.tensor([1])):
            target = save_checkpoint(Path(directory), Saved(), Saved(), optimizer, identity, cursor, torch)
            state = torch.load(target / "training_state.pt", weights_only=True, map_location="cpu")
        self.assertEqual(state["identity"], identity)
        self.assertEqual(state["cursor"], cursor)
        self.assertIn("optimizer", state)
        self.assertIn("cpu_rng", state)
        self.assertIn("cuda_rng", state)
