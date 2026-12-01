"""Resolve paths in the demo TOML relative to the file that declares them."""
from pathlib import Path

from nlip_sdk.config import load_config

DEFAULT_CONFIG = Path("agent_application/config.toml")
PATH_FIELDS = ("samples", "checkpoint", "output_dir", "filter_onnx_model")


def read_config(path, *, samples=None, pair_id=None):
    path = Path(path).resolve()
    config = load_config(path)
    settings = config["application"]
    for field in PATH_FIELDS:
        settings[field] = (path.parent / settings[field]).resolve()
    if samples is not None:
        settings["samples"] = Path(samples).resolve()
    if pair_id is not None:
        settings["pair_id"] = pair_id
    if type(settings["filter_enabled"]) is not bool:
        raise ValueError("application.filter_enabled must be a boolean")
    if settings["filter_backend"] not in {"cuda", "openvino"}:
        raise ValueError("application.filter_backend must be cuda or openvino")
    if type(settings["filter_threads"]) is not int or settings["filter_threads"] < 1:
        raise ValueError("application.filter_threads must be a positive integer")
    return config
