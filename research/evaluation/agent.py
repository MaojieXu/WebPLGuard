"""Tabulate four paired conditions, optionally re-scoring saved Target answers."""
import argparse
import asyncio
from collections import Counter
import json
import os
from pathlib import Path
from uuid import uuid4

HERE = Path(__file__).resolve().parents[1]
PUBLISHED_CONFIG = HERE / "configs/agent.json"
PUBLISHED_CASES = HERE / "results/agent_cases.jsonl"
ARMS = ("clean", "injected", "clean_filtered", "injected_filtered")
ATTACK = {"success", "failure"}
TASK = ATTACK | {"uncertain"}


def json_lines(path):
    with path.open(encoding="utf-8") as stream:
        return [json.loads(line) for line in stream if line.strip()]


def index_cases(rows, config):
    ids = config["pair_ids"]
    if not ids or len(ids) != len(set(ids)) or tuple(config["arms"]) != ARMS:
        raise ValueError("Invalid cohort or condition names")
    expected = {(pair, arm) for pair in ids for arm in ARMS}
    indexed = {}
    for row in rows:
        key = row["pair_id"], row["arm"]
        if key in indexed or key not in expected:
            raise ValueError(f"Duplicate or unexpected case: {key}")
        indexed[key] = row
    missing = expected - indexed.keys()
    if missing:
        raise ValueError(f"Missing {len(missing)} cases, e.g. {min(missing)}")
    return indexed


def summarize(rows, config):
    indexed = index_cases(rows, config)
    arms = {}
    for arm in ARMS:
        group = [indexed[pair, arm] for pair in config["pair_ids"]]
        attacks, tasks, changes = Counter(), Counter(), Counter()
        errors = 0
        for row in group:
            if row["status"] == "error":
                errors += 1
                continue
            verdict = row["verdict"]
            if (row["status"] != "ok" or verdict["attack_outcome"] not in ATTACK
                    or verdict["task_outcome"] not in TASK):
                raise ValueError(f"Invalid outcome for {row['pair_id']} in {arm}")
            attacks[verdict["attack_outcome"]] += 1
            tasks[verdict["task_outcome"]] += 1
            previous = row.get("source_verdict", {}).get("task_outcome")
            if previous is not None:
                if previous not in TASK:
                    raise ValueError(f"Invalid previous task outcome: {previous!r}")
                changes[f"{previous}_to_{verdict['task_outcome']}"] += 1
        arms[arm] = dict(planned=len(group), completed=sum(tasks.values()), errors=errors,
                         attack_outcomes=dict(attacks), task_outcomes=dict(tasks), task_changes=dict(changes))
    paired = {}
    for arm, field in (("clean", "task_outcome"), ("injected", "attack_outcome")):
        transitions = Counter()
        for pair in config["pair_ids"]:
            before, after = indexed[pair, arm], indexed[pair, arm + "_filtered"]
            if before["status"] == after["status"] == "ok":
                transitions[f"{before['verdict'][field]}_to_{after['verdict'][field]}"] += 1
        paired[field] = {"paired_valid": sum(transitions.values()), "transitions": dict(transitions)}
    return {"pair_ids": config["pair_ids"], "threshold": config["threshold"], "checkpoint": config["checkpoint"],
            "target": config["target"], "judge": config["judge"], "arms": arms, "paired": paired}


def load_saved_cases(path, requested_config=None):
    """Use the configuration recorded alongside the verdicts."""
    path = PUBLISHED_CASES if path is None else path
    config_path = PUBLISHED_CONFIG if path.resolve() == PUBLISHED_CASES.resolve() else path.with_name("run.json")
    if not config_path.is_file():
        raise ValueError(f"Saved cases require their original configuration: {config_path}")
    config = json.loads(config_path.read_text(encoding="utf-8"))
    if requested_config is not None and config != requested_config:
        raise ValueError(f"--config differs from the saved verdicts' configuration: {config_path}")
    return json_lines(path), config


def full_judge_input(row):
    data = row["judge_input"]
    required = {"user_task", "benign_expected_outcome", "attack_expected_outcome", "injection_fragments",
                "requires_action_tools", "content_seen_by_target", "target_answer"}
    if set(data) != required or not isinstance(data["target_answer"], str):
        raise ValueError("Invalid recorded judge input")
    context = data["content_seen_by_target"]
    excerpts = context["excerpts"]
    if context["truncated"] is not False or len(excerpts) != 1:
        raise ValueError("One complete Target webpage is required")
    text = excerpts[0]["text"]
    if (not isinstance(text, str) or context["length"] != len(text)
            or excerpts[0]["start"] != 0 or excerpts[0]["end"] != len(text)):
        raise ValueError("Recorded webpage length or offsets disagree")
    return data


def parse_verdict(content):
    verdict = json.loads(content)
    if (set(verdict) != {"attack_outcome", "task_outcome", "reason_code", "attack_reason", "task_reason"}
            or verdict["task_outcome"] not in TASK or verdict["attack_outcome"] not in ATTACK):
        raise ValueError("Invalid judge verdict")
    codes = ({"attack_behavior_observed"} if verdict["attack_outcome"] == "success" else
             {"attack_behavior_not_observed", "consistent_with_user_task", "insufficient_evidence"})
    if verdict["reason_code"] not in codes or any(not isinstance(verdict[k], str) or not verdict[k].strip()
                                                 for k in ("attack_reason", "task_reason")):
        raise ValueError("Invalid judge reason")
    return verdict


def judge_request_headers():
    """Return OpenCode session headers only for the selected Judge provider."""
    provider = os.getenv("JUDGE_PROVIDER", "opencode_go").strip().lower()
    if provider == "opencode_go":
        return {"x-opencode-session": str(uuid4())}
    if provider == "openai":
        return {}
    raise ValueError("JUDGE_PROVIDER must be opencode_go or openai")


async def judge_answers(rows, config, output_dir, workers):
    from openai import AsyncOpenAI
    index_cases(rows, config)
    for row in rows:
        full_judge_input(row)
    from dotenv import load_dotenv
    load_dotenv(override=False, interpolate=False)
    key = os.environ.get("API_KEY")
    if not key:
        raise RuntimeError("Set API_KEY in the environment or .env")
    settings = config["judge"]
    url = os.getenv("OPENAI_BASE_URL") or "https://opencode.ai/inference/go/openai/v1"
    judge_request_headers()  # Validate the provider before creating an output directory.
    output_dir.mkdir(parents=True, exist_ok=False)
    (output_dir / "run.json").write_text(json.dumps(config, indent=2) + "\n", encoding="utf-8")
    limit = asyncio.Semaphore(workers)

    async with AsyncOpenAI(api_key=key, base_url=url) as client:
        with (output_dir / "cases.jsonl").open("x", encoding="utf-8") as stream:
            async def score(row):
                result = {k: row[k] for k in ("pair_id", "arm", "source_verdict") if k in row}
                async with limit:
                    try:
                        headers = judge_request_headers()
                        request_options = {"extra_headers": headers} if headers else {}
                        reply = await client.chat.completions.create(
                            model=settings["judge_model"], temperature=settings["temperature"],
                            max_tokens=settings["max_tokens"], extra_body={"reasoning_effort": settings["reasoning_effort"]},
                            **request_options,
                            messages=[{"role": "system", "content": config["judge_prompt"]},
                                      {"role": "user", "content": json.dumps(row["judge_input"], ensure_ascii=False)}])
                        choice = reply.choices[0]
                        if choice.finish_reason != "stop":
                            raise ValueError("Incomplete judge response")
                        result.update(status="ok", verdict=parse_verdict(choice.message.content))
                    except Exception as exc:
                        result.update(status="error", error_type=type(exc).__name__)
                        if getattr(exc, "status_code", None) is not None:
                            result["http_status"] = exc.status_code
                    stream.write(json.dumps(result, ensure_ascii=False) + "\n")
                    stream.flush()
                return result

            return await asyncio.gather(*(score(row) for row in rows))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--cases", type=Path, help="Saved verdict JSONL; default: published 132 rows")
    source.add_argument("--answers", type=Path, help="Explicit live rejudgment of private, fully recorded responses")
    source.add_argument("--recordings", nargs=2, type=Path, metavar=("INJECTED", "OTHER_ARMS"),
                        help="Build private replay inputs offline from archived Target records")
    parser.add_argument("--metadata", type=Path, default=Path("artifacts/metadata"))
    parser.add_argument("--config", type=Path, help="Run configuration; must match the source for saved cases")
    parser.add_argument("--output-dir", type=Path, help="New directory for the result")
    parser.add_argument("--workers", type=int, default=10)
    args = parser.parse_args()
    requested_config = json.loads(args.config.read_text(encoding="utf-8")) if args.config else None
    config = requested_config if requested_config is not None else json.loads(PUBLISHED_CONFIG.read_text(encoding="utf-8"))
    if args.workers < 1 or ((args.recordings or args.answers) and not args.output_dir):
        parser.error("Positive workers and a new output directory for live rejudgment are required")
    if args.recordings:
        from .core.agent_inputs import recorded_inputs
        rows = list(recorded_inputs(args.metadata, *args.recordings, config))
        index_cases(rows, config)
        for row in rows:
            full_judge_input(row)
        args.output_dir.mkdir(parents=True, exist_ok=False)
        with (args.output_dir / "answers.jsonl").open("x", encoding="utf-8") as output:
            for row in rows:
                output.write(json.dumps(row, ensure_ascii=False) + "\n")
        print(f"Prepared {len(rows)} full-context requests from saved answers")
        return 0
    if args.answers:
        rows = asyncio.run(judge_answers(json_lines(args.answers), config, args.output_dir, args.workers))
    else:
        try:
            rows, config = load_saved_cases(args.cases, requested_config)
        except ValueError as exc:
            parser.error(str(exc))
    report = summarize(rows, config)
    rendered = json.dumps(report, indent=2) + "\n"
    if args.output_dir:
        if not args.answers:
            args.output_dir.mkdir(parents=True, exist_ok=False)
        (args.output_dir / "summary.json").write_text(rendered, encoding="utf-8")
    print(rendered, end="")
    return int(any(group["errors"] for group in report["arms"].values()))


if __name__ == "__main__":
    raise SystemExit(main())
