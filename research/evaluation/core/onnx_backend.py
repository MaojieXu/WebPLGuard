"""ONNX export and explicit CPU execution providers used in the runtime comparison."""
import json
from pathlib import Path
from types import SimpleNamespace
from tempfile import TemporaryDirectory

import numpy as np
import torch
from webplguard.filter import MarkdownFilter

class ExportFilter(torch.nn.Module):
    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, input_ids, attention_mask):
        return self.model(input_ids=input_ids, attention_mask=attention_mask).logits.float()


def export(detector, path):
    example = torch.ones((1, 256), dtype=torch.long)
    with torch.no_grad():
        torch.onnx.export(
            ExportFilter(detector.model).eval(),
            (example, example),
            str(path),
            input_names=["input_ids", "attention_mask"],
            output_names=["logits"],
            dynamic_axes={"input_ids": {1: "sequence"}, "attention_mask": {1: "sequence"},
                          "logits": {1: "sequence"}},
            opset_version=18,
            dynamo=False,
        )



def export_model(checkpoint, path, precision):
    detector = MarkdownFilter(checkpoint, device="cpu", precision=precision)
    path.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=path.parent) as folder:
        # Use a single ONNX file for this 61M model.
        staged = Path(folder) / "model.onnx"
        export(detector, staged)
        if len(list(Path(folder).iterdir())) != 1:
            raise ValueError("Unexpected external tensor data")
        staged.rename(path)


def onnx_weight_precision(path):
    """Identify floating-point parameter storage without loading external weights."""
    import onnx

    graph = onnx.load(str(path), load_external_data=False).graph
    precisions = {onnx.TensorProto.FLOAT: "fp32", onnx.TensorProto.BFLOAT16: "bf16",
                  onnx.TensorProto.FLOAT16: "fp16", onnx.TensorProto.DOUBLE: "fp64"}
    integer_types = {onnx.TensorProto.INT32, onnx.TensorProto.INT64, onnx.TensorProto.BOOL}
    types = {tensor.data_type for tensor in graph.initializer} - integer_types
    if len(types) != 1 or not types <= precisions.keys():
        raise ValueError("Expected ONNX initializers with a single supported floating-point precision")
    return precisions[types.pop()]


def load_ort(path, threads, use_openvino):
    import onnxruntime as ort

    options = ort.SessionOptions()
    options.intra_op_num_threads = threads
    options.inter_op_num_threads = 1
    options.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
    provider = "OpenVINOExecutionProvider" if use_openvino else "CPUExecutionProvider"
    if provider not in ort.get_available_providers():
        raise RuntimeError(f"{provider} is unavailable in this onnxruntime installation")
    properties = {}
    if use_openvino:
        device = {"INFERENCE_PRECISION_HINT": "bf16", "INFERENCE_NUM_THREADS": str(threads),
                  "NUM_STREAMS": "1", "PERFORMANCE_HINT": "LATENCY"}
        properties = {"device_type": "CPU", "load_config": json.dumps({"CPU": device})}
        options.add_session_config_entry("session.disable_cpu_ep_fallback", "1")
    session = ort.InferenceSession(str(path), sess_options=options, providers=[(provider, properties)])
    session.disable_fallback()
    if provider not in session.get_providers():
        raise RuntimeError(f"Session did not honor the requested {provider}")

    def predict(input_ids, attention_mask):
        inputs = {"input_ids": input_ids.numpy(), "attention_mask": attention_mask.numpy()}
        logits, = session.run(["logits"], inputs)
        return SimpleNamespace(logits=torch.from_numpy(np.array(logits, copy=True)))

    return predict
