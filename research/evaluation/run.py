"""Run a specific evaluation, baseline, analysis or verification task."""
import argparse
from importlib import import_module
import sys

TASKS = {
    "lines": ("research.evaluation.lines", "Evaluate line-level detection"),
    "agent": ("research.evaluation.agent", "Evaluate the four agent conditions"),
    "benchmark": ("research.evaluation.benchmark", "Benchmark CPU filtering"),
    "baseline-lines": ("research.evaluation.baselines.protectai_lines", "Evaluate the Protect AI line baseline"),
    "baseline-chunks": ("research.evaluation.baselines.protectai_chunks", "Evaluate the Protect AI chunk baseline"),
    "analyze-cases": ("research.evaluation.analysis.case_uncertainty", "Analyze paired-case uncertainty"),
    "analyze-pages": ("research.evaluation.analysis.page_detections", "Analyze page-level detections"),
    "verify-baseline": ("research.evaluation.verification.protectai_predictions", "Verify baseline predictions"),
    "verify-pages": ("research.evaluation.verification.page_results", "Verify saved page results"),
    "verify-paper": ("research.evaluation.verification.paper_results", "Audit saved paper results"),
}


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    parser = argparse.ArgumentParser(
        description=__doc__,
        epilog="For task-specific options: python -m research.evaluation.run TASK --help")
    parser.add_argument("task", choices=TASKS, help="Evaluation task to run")
    if not argv or argv[0] in ("-h", "--help"):
        parser.parse_args(argv)
    task = parser.parse_args(argv[:1]).task
    module_name, _ = TASKS[task]
    module = import_module(module_name)
    original = sys.argv
    try:
        sys.argv = [f"{parser.prog} {task}", *argv[1:]]
        return module.main()
    finally:
        sys.argv = original


if __name__ == "__main__":
    raise SystemExit(main())
