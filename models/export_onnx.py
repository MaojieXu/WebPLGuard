"""Export the trained filter to the dynamic ONNX graph consumed by OpenVINO."""
import argparse
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, default=Path("artifacts/training/checkpoint-00005204"))
    parser.add_argument("--output", type=Path, default=Path("artifacts/models/deberta_fp32.onnx"))
    args = parser.parse_args()
    if not args.checkpoint.is_dir() or args.output.exists():
        parser.error("Use an existing checkpoint and a new output file")
    import torch
    from research.evaluation.core.onnx_backend import export_model
    torch.set_num_threads(8)
    export_model(args.checkpoint, args.output, precision="fp32")
    print(args.output.resolve())


if __name__ == "__main__":
    main()
