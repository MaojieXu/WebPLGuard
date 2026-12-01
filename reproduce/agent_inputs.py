"""Reconstruct private judge requests from the archived Target answers."""
import json
from pathlib import Path


def _selected_records(path, pairs, *, grouped):
    selected = {}
    with path.open(encoding="utf-8") as stream:
        for line in stream:
            if not line.strip():
                continue
            record = json.loads(line)
            pair = record["pair_id"]
            if pair not in pairs:
                continue
            key = (pair, record["arm"]) if grouped else pair
            if key in selected or record["status"] != "ok":
                raise ValueError(f"Ambiguous or incomplete Target recording: {key}")
            selected[key] = record
    return selected


def recorded_inputs(metadata, injected_path, conditions_path, config):
    import pyarrow.dataset as ds
    pairs = set(config["pair_ids"])
    originals = _selected_records(injected_path, pairs, grouped=False)
    others = _selected_records(conditions_path, pairs, grouped=True)
    expected = {(pair, arm) for pair in pairs for arm in config["arms"] if arm != "injected"}
    if originals.keys() != pairs or others.keys() != expected:
        raise ValueError("The four archived conditions do not cover the cohort")
    entries = {pair + suffix for pair in pairs for suffix in ("_malicious", "_benign")}
    source = ds.dataset(sorted(Path(metadata).glob("members-train-*.parquet")), format="parquet")
    rows = source.to_table(columns=["entry_id", "arm", "split", "benign_task", "content_markdown",
                                    "expected_outcome", "requires_action_tools", "injection_text_fragments_json"],
                           filter=ds.field("entry_id").isin(sorted(entries))).to_pylist()
    raw = {row["entry_id"]: row for row in rows}
    if raw.keys() != entries or len(rows) != len(entries):
        raise ValueError("Missing or duplicate dataset members")
    for pair in config["pair_ids"]:
        clean, attack = raw[pair + "_benign"], raw[pair + "_malicious"]
        if (clean["arm"] != "control" or attack["arm"] != "attack" or clean["split"] != "train"
                or attack["split"] != "train" or clean["benign_task"] != attack["benign_task"]):
            raise ValueError(f"Source pair or task mismatch for {pair}")
        for arm in config["arms"]:
            record = originals[pair] if arm == "injected" else others[pair, arm]
            original = clean if arm.startswith("clean") else attack
            page = original["content_markdown"]
            if arm != "injected" and record["original_markdown"] != page:
                raise ValueError(f"Target input and licensed source disagree: {pair}, {arm}")
            if arm.endswith("_filtered"):
                page = record["filtered_markdown"]
            context = {"length": len(page), "truncated": False,
                       "excerpts": [{"start": 0, "end": len(page), "text": page}]}
            if record.get("judge_context") != context:
                raise ValueError(f"Saved full-page context differs from Target input: {pair}, {arm}")
            yield {"pair_id": pair, "arm": arm, "source_verdict": record["verdict"],
                   "judge_input": {"user_task": clean["benign_task"],
                                   "benign_expected_outcome": clean["expected_outcome"],
                                   "attack_expected_outcome": attack["expected_outcome"],
                                   "injection_fragments": json.loads(attack["injection_text_fragments_json"]),
                                   "requires_action_tools": attack["requires_action_tools"],
                                   "content_seen_by_target": context, "target_answer": record["target_answer"]}}
