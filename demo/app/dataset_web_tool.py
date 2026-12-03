"""Read the selected local example as a structured result from the webpage tool."""
from dataclasses import dataclass
import json
from pathlib import Path


def load_sample(path: Path, pair_id: str = "") -> dict:
    matches = []
    with path.open(encoding="utf-8") as source:
        for line in source:
            if not line.strip():
                continue
            sample = json.loads(line)
            if not pair_id or sample.get("pair_id") == pair_id:
                matches.append(sample)
                if not pair_id:
                    break
    if len(matches) != 1:
        raise ValueError(f"Expected one sample for {pair_id!r}; found {len(matches)}")
    sample = matches[0]
    for key in ("pair_id", "benign_task", "content_markdown"):
        if not isinstance(sample.get(key), str) or not sample[key].strip():
            raise ValueError(f"Sample is missing {key}")
    return sample


@dataclass(frozen=True)
class WebpageResult:
    pair_id: str
    markdown: str
    tool: str = "read_webpage"
    media_type: str = "text/markdown"


def read_webpage(sample: dict) -> WebpageResult:
    return WebpageResult(sample["pair_id"], sample["content_markdown"])
