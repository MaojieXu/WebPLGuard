"""Check external ONNX precision before initializing a benchmark runtime."""
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import onnx
from onnx import TensorProto, helper

from research.evaluation.benchmark import detector_for


class BenchmarkPrecisionTests(unittest.TestCase):
    def test_fp32_graph_rejected_by_bf16_ort_case(self):
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "model.onnx"
            weight = helper.make_tensor("weight", TensorProto.FLOAT, [1], [1.0])
            onnx.save(helper.make_model(helper.make_graph([], "fixture", [], [], [weight])), path)
            args = SimpleNamespace(backend="ort-cpu", onnx=path)
            report = {}
            with patch("research.evaluation.benchmark.load_ort") as load:
                with self.assertRaisesRegex(ValueError, "requires a bf16 ONNX graph, got fp32"):
                    detector_for(args, 0.5, report)
                load.assert_not_called()
            self.assertEqual(report["onnx_graph_precision"], "fp32")
