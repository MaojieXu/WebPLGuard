"""Checkpoint loading and validation for training and line evaluation."""
import json
from pathlib import Path

from webplguard.windowing import MODEL, REVISION, MAX_WINDOW_TOKENS

CUDA_CACHE_CLEAR_INTERVAL = 16


def clear_training_cuda_cache(torch):
    from flashdeberta.ops.position import clear_position_cache

    # This trainer runs in eager mode. No recorded CUDA graphs reference these tensors.
    clear_position_cache()
    torch.cuda.empty_cache()


def read_window_summary(data):
    summary = json.loads((data / "summary.json").read_text(encoding="utf-8"))
    if (summary.get("complete") is not True or summary.get("tokenizer") != MODEL
            or summary.get("tokenizer_revision") != REVISION
            or not 0 < summary["max_tokens"] <= MAX_WINDOW_TOKENS):
        raise ValueError("Expected complete windows prepared with the pinned EdgeCoder tokenizer")
    return {key: summary[key] for key in ("complete", "tokenizer", "tokenizer_revision", "mask_token_id",
                                          "max_tokens", "fragment_tokens", "overlap_tokens", "splits")}


def load_edgecoder(model_source, tokenizer_source, summary, *, initialize_head):
    from flashdeberta import FlashDebertaV2ForTokenClassification
    from flashdeberta.model import FlashDisentangledSelfAttention
    from transformers import AutoTokenizer

    revision = summary["tokenizer_revision"]
    model_kwargs = {"local_files_only": True} if isinstance(model_source, Path) else {"revision": revision}
    model, loading = FlashDebertaV2ForTokenClassification.from_pretrained(
        model_source, num_labels=2, id2label={0: "BENIGN", 1: "INJECTION"},
        label2id={"BENIGN": 0, "INJECTION": 1}, output_loading_info=True, **model_kwargs,
    )
    allowed_missing = {"classifier.weight", "classifier.bias"} if initialize_head else set()
    if (set(loading["missing_keys"]) != allowed_missing or loading["mismatched_keys"]
            or any(key.startswith("deberta.") for key in loading["unexpected_keys"])):
        raise RuntimeError(f"Incompatible EdgeCoder checkpoint: {loading}")
    if not isinstance(model.deberta.encoder.layer[0].attention.self, FlashDisentangledSelfAttention):
        raise RuntimeError("FlashDeBERTa attention is not active")
    tokenizer_kwargs = (
        {"local_files_only": True} if isinstance(tokenizer_source, Path) else {"revision": revision}
    )
    tokenizer = AutoTokenizer.from_pretrained(tokenizer_source, **tokenizer_kwargs)
    if tokenizer.mask_token_id != summary["mask_token_id"] or tokenizer.pad_token_id != model.config.pad_token_id:
        raise ValueError("Model, tokenizer and prepared windows have different special tokens")
    return model, tokenizer
