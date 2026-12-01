"""Extractive line filtering with shared windowing and selectable inference backends."""
import math
from types import SimpleNamespace
from pathlib import Path

from typing import TypedDict

from .preprocessing import clean_page


class FilterResult(TypedDict):
    cleaned_markdown: str
    removed_lines: list[int]
    window_count: int


class MarkdownFilter:
    """Load a local checkpoint once and filter Markdown pages at a line threshold."""

    def __init__(
        self, checkpoint: Path, threshold: float = 0.5, *, device: str = "cuda",
        precision: str | None = None, onnx_model: Path | None = None, threads: int = 8,
        cpu_predictor=None,
    ):
        import torch
        from transformers import AutoTokenizer
        from .windowing import WindowBuilder, tokenizer_settings

        checkpoint = Path(checkpoint)
        if not checkpoint.is_dir():
            raise FileNotFoundError(f"Missing local tokenizer/checkpoint directory: {checkpoint}")

        if not 0 <= threshold <= 1:
            raise ValueError("threshold must be between 0 and 1")
        if device not in ("cpu", "cuda"):
            raise ValueError("device must be cpu or cuda")
        precision = precision or ("bf16" if device == "cuda" else "fp32")
        if precision not in ("fp32", "bf16", "int8") or (device == "cuda" and precision != "bf16"):
            raise ValueError("CUDA supports bf16; CPU supports fp32, bf16 or int8")

        self.torch, self.threshold, self.device = torch, threshold, device
        self.tokenizer = AutoTokenizer.from_pretrained(checkpoint, local_files_only=True)
        if cpu_predictor is not None:
            if device != "cpu" or onnx_model is not None:
                raise ValueError("A CPU predictor requires device=cpu and no other backend")
            self.model = cpu_predictor
        elif onnx_model is not None:
            if device != "cpu" or precision != "bf16" or threads < 1:
                raise ValueError("OpenVINO requires CPU BF16 and a positive thread count")
            self.model = _load_openvino(Path(onnx_model), threads)
        else:
            if device == "cuda":
                from flashdeberta import FlashDebertaV2ForTokenClassification
                from flashdeberta.model import FlashDisentangledSelfAttention

                if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
                    raise RuntimeError("FlashDeBERTa inference requires CUDA with BF16 support")
                model_class = FlashDebertaV2ForTokenClassification
            else:
                from transformers import DebertaV2ForTokenClassification

                model_class = DebertaV2ForTokenClassification
            dtype = torch.bfloat16 if precision == "bf16" else torch.float32
            model, info = model_class.from_pretrained(
                checkpoint, num_labels=2, output_loading_info=True, local_files_only=True, dtype=dtype
            )
            if info["missing_keys"] or info["mismatched_keys"] or any(
                key.startswith("deberta.") for key in info["unexpected_keys"]
            ):
                raise RuntimeError(f"Incompatible checkpoint: {info}")
            if device == "cuda" and not isinstance(model.deberta.encoder.layer[0].attention.self, FlashDisentangledSelfAttention):
                raise RuntimeError("FlashDeBERTa attention is not active")
            self.model = model.to(device=device, dtype=dtype).eval()
            if precision == "int8":
                self.model = torch.ao.quantization.quantize_dynamic(
                    self.model, {torch.nn.Linear}, dtype=torch.qint8, inplace=True
                )
        self.builder = WindowBuilder(*tokenizer_settings(self.tokenizer))

    def filter(self, task: str, markdown: str) -> FilterResult:
        """Return retained Markdown, sorted one-based removed lines, and window count."""
        if not isinstance(task, str) or not isinstance(markdown, str):
            raise TypeError("task and markdown must be strings")
        model_text, original_lines = clean_page(markdown)
        page = {"pair_id": "inference", "group_id": "inference", "entry_id": "inference",
                "split": "test", "arm": "unknown", "benign_task": task,
                "localization_status": "unresolved", "content_markdown": model_text,
                "original_line_numbers": original_lines,
                "prompt_injection_lines": None, "evidence_spans": [], "unmapped_evidence_lines": []}
        windows, _ = self.builder.prepare_page(page)
        scores = {}
        with self.torch.inference_mode():
            for window in windows:
                ids = self.torch.tensor([window["input_ids"]], device=self.device)
                logits = self.model(input_ids=ids, attention_mask=self.torch.ones_like(ids)).logits
                fragments = [part for part in window["fragments"] if not part["overlap"]]
                positions = [part["mask_position"] for part in fragments]
                probabilities = logits[0, positions].float().softmax(-1)[:, 1].cpu().tolist()
                for fragment, score in zip(fragments, probabilities, strict=True):
                    if not math.isfinite(score):
                        raise ValueError("Filter produced a non-finite injection score")
                    line = fragment["original_line_id"]
                    scores[line] = max(score, scores.get(line, 0.0))
        removed = sorted(line for line, score in scores.items() if score >= self.threshold)
        retained = markdown
        if removed:
            removed_set = set(removed)
            retained = "".join(line for i, line in enumerate(markdown.splitlines(keepends=True), 1)
                               if i not in removed_set)
        return {"cleaned_markdown": retained, "removed_lines": removed, "window_count": len(windows)}


def _load_openvino(path: Path, threads: int):
    import numpy as np
    import openvino as ov
    import torch

    if not path.is_file():
        raise FileNotFoundError(f"OpenVINO ONNX model not found: {path}")
    compiled = ov.Core().compile_model(str(path), "CPU", {
        "INFERENCE_PRECISION_HINT": "bf16",
        "INFERENCE_NUM_THREADS": threads,
        "NUM_STREAMS": 1,
        "PERFORMANCE_HINT": "LATENCY",
    })
    request = compiled.create_infer_request()
    output = compiled.output(0)

    def predict(input_ids, attention_mask):
        results = request.infer({"input_ids": input_ids.numpy(), "attention_mask": attention_mask.numpy()})
        return SimpleNamespace(logits=torch.from_numpy(np.array(results[output], copy=True)))

    return predict
