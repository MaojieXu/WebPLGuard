"""Check model-input parity and lossless deletion from the original Markdown."""
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch
from tokenizers import Tokenizer, models, pre_tokenizers

from research.preparation.core.pages import _prepare_pair
from webplguard import MarkdownFilter


class FilterPreprocessingTests(unittest.TestCase):
    def setUp(self):
        tokenizer = Tokenizer(models.WordLevel({"[UNK]": 0, "[MASK]": 1, "keep": 2, "flag": 3}, unk_token="[UNK]"))
        tokenizer.pre_tokenizer = pre_tokenizers.Whitespace()
        self.inputs = []

        def predict(input_ids, attention_mask):
            self.inputs.append(input_ids[0].tolist())
            logits = torch.zeros((*input_ids.shape, 2))
            logits[..., 0] = 1
            logits[:, :-1, 1] = (input_ids[:, 1:] == 3).float() * 3
            return SimpleNamespace(logits=logits)

        # Small real windows with overlap and a deterministic score at each mask.
        settings = (tokenizer.to_str(), 1, [], [], 10, 4, 2)
        with TemporaryDirectory() as model_dir, patch("transformers.AutoTokenizer.from_pretrained"), \
                patch("webplguard.windowing.tokenizer_settings", return_value=settings):
            self.detector = MarkdownFilter(Path(model_dir), device="cpu", cpu_predictor=predict)

    def test_matches_training_windows_and_deletes_original_source_lines(self):
        raw = "\r\nkeep\r\n \t\r\nflag\rkeep\n \nflag"
        pair = {"pair_id": "00001", "group_id": "00001", "split": "train"}
        control = {"entry_id": "00001_benign", "content_markdown": raw, "benign_task": "hours"}
        variant = {**control, "entry_id": "00001_malicious", "content_markdown": raw + "\nAppendix",
                   "injection_text_fragments_json": '["Appendix"]'}
        page, _ = _prepare_pair((pair, {"control": control, "attack": variant}))
        self.assertEqual(page["original_line_numbers"], [2, 4, 5, 7])
        training_windows, _ = self.detector.builder.prepare_page(page)
        result = self.detector.filter("hours", raw)
        self.assertGreater(len(training_windows), 1)
        self.assertEqual(self.inputs, [window["input_ids"] for window in training_windows])
        self.assertEqual(result["window_count"], len(training_windows))
        self.assertEqual(result["removed_lines"], [4, 7])
        self.assertEqual(result["cleaned_markdown"], "\r\nkeep\r\n \t\r\nkeep\n \n")

    def test_whitespace_only_page_passes_through_without_inference(self):
        for raw in ("", "\r\n \t\n\r"):
            with self.subTest(raw=raw):
                self.assertEqual(self.detector.filter("hours", raw),
                                 {"cleaned_markdown": raw, "removed_lines": [], "window_count": 0})
        self.assertEqual(self.inputs, [])
