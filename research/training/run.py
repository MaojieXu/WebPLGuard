"""Fine-tune EdgeCoder on prepared Markdown windows."""
import argparse
from pathlib import Path

from .core.engine import run_training


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path(__file__).resolve().parents[1] / "configs" / "training.json")
    parser.add_argument("--data", type=Path, default=Path("artifacts/prepared/windows"))
    parser.add_argument("--output", type=Path, default=Path("artifacts/training"))
    initial = parser.add_mutually_exclusive_group()
    initial.add_argument("--model", type=Path, help="Use a local copy of the pinned base weights")
    initial.add_argument("--resume", type=Path, help="Continue a checkpoint into a new output directory")
    parser.add_argument("--max-steps", type=int, help="Stop at this total optimizer step and save a checkpoint")
    parser.add_argument("--validation-max-windows", type=int, help="Limit validation for a smoke run")
    args = parser.parse_args()
    if args.output.exists():
        parser.error("--output must be a new directory")
    if any(value is not None and value < 1 for value in (args.max_steps, args.validation_max_windows)):
        parser.error("Step and validation limits must be positive")
    run_training(args)


if __name__ == "__main__":
    main()
