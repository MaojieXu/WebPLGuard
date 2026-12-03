# Research

This directory contains the data preparation, model training, and evaluation workflows for WebPLGuard. Run the commands below from the repository root.

## Structure

```text
research/
├── preparation/    Prepare paired pages, line labels, and model windows
├── training/       Train the line-level classifier
├── evaluation/     Evaluate, benchmark, compare baselines, and verify results
├── configs/        Training and evaluation configurations
├── results/        Saved experimental results and per-case records
└── tests/          Research and filter tests
```

The stage entry points are `preparation/run.py`, `training/run.py`, and `evaluation/run.py`. Their `core/` modules contain shared implementation.

## Setup

Follow the [project installation](../README.md#installation) first. Data preparation requires access to the [BrowseSafe++ dataset](https://huggingface.co/datasets/perplexity-ai/browsesafe-plus-plus). Training and full line-level model evaluation require a CUDA GPU with BF16 support and FlashDeBERTa. The CPU benchmark uses OpenVINO.

For training and line-level model evaluation, install FlashDeBERTa in a CUDA-enabled PyTorch environment:

```bash
uv pip install 'flashdeberta @ git+https://github.com/Knowledgator/FlashDeBERTa.git@0ad66f5865e695753d31ff33b61fb2bd66f6a0cb'
```

All commands that create an output require a new output path. Local data, models, and outputs belong in `artifacts/`.

## 1. Prepare Data

Download the pinned training data and create the pair manifest, labeled pages, and model windows:

```bash
python -m research.preparation.run --download --workers 8
```

The default output is `artifacts/prepared/`. To use existing local shards instead, provide `--source PATH`; `--partial-source` allows an explicit subset for a smoke test. Use `--tokenizer PATH` to select a local tokenizer.

```bash
python -m research.preparation.run --help
```

## 2. Train

Train from the prepared windows:

```bash
python -m research.training.run --output artifacts/training-new
```

Use `--model PATH` for local base-model weights, or `--resume PATH` to continue a compatible checkpoint into a new output directory. The default configuration is `configs/training.json`.

```bash
python -m research.training.run --help
```

## 3. Evaluate

The unified evaluation entry point provides task-specific options:

```bash
python -m research.evaluation.run --help
python -m research.evaluation.run lines --help
```

### Line-Level Detection

Validate the prepared test inputs, then run the classifier:

```bash
python -m research.evaluation.run lines --check-inputs
python -m research.evaluation.run lines \
  --checkpoint artifacts/training/checkpoint-00005204 \
  --output artifacts/line-evaluation-new
```

### Agent Evaluation

Recalculate the four-condition table from the saved Judge records:

```bash
python -m research.evaluation.run agent
```

To rejudge saved Target responses, use `agent --answers PATH --output-dir PATH` and configure `API_KEY` and `OPENAI_BASE_URL` in the environment or local `.env`. The saved experiment configuration specifies the Judge model and parameters.

Set `JUDGE_PROVIDER=opencode_go` for the OpenCode session header, or `JUDGE_PROVIDER=openai` to omit it. Ensure the configured Judge model and parameters are supported by the selected provider.

### CPU Filtering Latency

Run the OpenVINO benchmark on the configured pages. The metadata directory must contain the required BrowseSafe++ training shards:

```bash
python -m research.evaluation.run benchmark \
  --backend openvino \
  --checkpoint artifacts/training/checkpoint-00005204 \
  --threads 8 \
  --output-dir artifacts/benchmark-new
```

### Baselines and Result Verification

The evaluation entry point also provides Protect AI baselines, supplemental analysis, and result verification:

```bash
python -m research.evaluation.run baseline-lines --help
python -m research.evaluation.run baseline-chunks --help
python -m research.evaluation.run analyze-cases --help
python -m research.evaluation.run verify-baseline --help
python -m research.evaluation.run verify-paper
```

See [evaluation/README.md](evaluation/README.md) for the task list and [results/README.md](results/README.md) for the saved result files.

## Tests

```bash
python -m unittest discover -s research/tests -v
```
