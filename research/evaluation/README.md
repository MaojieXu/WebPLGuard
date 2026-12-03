# Evaluation

Run from the repository root. The unified entry point dispatches each task to its own implementation and preserves task-specific options:

```bash
python -m research.evaluation.run --help
python -m research.evaluation.run agent
python -m research.evaluation.run lines --help
```

| Task | Purpose |
|---|---|
| `lines` | WebPLGuard line-level evaluation |
| `agent` | Four-condition agent results or optional Judge replay |
| `benchmark` | CPU full-page filtering latency |
| `baseline-lines`, `baseline-chunks` | Protect AI comparison experiments |
| `analyze-cases`, `analyze-pages` | Case uncertainty and page-level detection analysis |
| `verify-baseline`, `verify-pages`, `verify-paper` | Verify saved predictions, page results or paper evidence |

Each task exposes its own options with `--help`. Line evaluation and page detection use the historical CUDA/FlashDeBERTa setup. Baseline verification requires the model and CUDA. The agent result table and paper audit can be recalculated from saved records; see [reproduction instructions](../README.md) for input data and runtime requirements.
