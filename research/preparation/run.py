"""Prepare the pair manifest, labeled pages and model windows as one dataset."""
import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

from transformers import AutoTokenizer
from webplguard.windowing import MODEL, REVISION, tokenizer_settings
from research.preparation.core.dataset import download_training_data, write_manifest
from research.preparation.core.pages import build_pages
from research.preparation.core.parallel import DEFAULT_WORKERS
from research.preparation.core.windows import build_windows


def prepare_data(source, output, *, download, partial, tokenizer_path, seed, workers):
    """Prepare the pair manifest, labeled pages and model windows."""
    if download:
        download_training_data(source)
    tokenizer = (AutoTokenizer.from_pretrained(tokenizer_path, local_files_only=True) if tokenizer_path
                 else AutoTokenizer.from_pretrained(MODEL, revision=REVISION))
    settings = tokenizer_settings(tokenizer)
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as temp:
        stage = Path(temp) / "prepared"
        stage.mkdir()
        manifest = stage / "pairs.parquet"
        summary = write_manifest(source, manifest, seed, partial)
        build_pages(manifest, source, stage / "pages", workers)
        build_windows(stage / "pages", stage / "windows", workers, settings)
        (stage / "split.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
        stage.rename(output)
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=Path("artifacts/metadata"))
    parser.add_argument("--output", type=Path, default=Path("artifacts/prepared"))
    parser.add_argument("--download", action="store_true", help="Acquire the pinned training metadata in --source")
    parser.add_argument("--partial-source", action="store_true", help="Use an explicit local subset for smoke tests")
    parser.add_argument("--tokenizer", type=Path, help="Local copy of the pinned EdgeCoder tokenizer")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--workers", type=int, default=DEFAULT_WORKERS)
    args = parser.parse_args()
    if args.output.exists() or args.workers < 1 or (args.partial_source and args.download):
        parser.error("Use a new output, positive worker count and only one source mode")
    summary = prepare_data(args.source, args.output, download=args.download, partial=args.partial_source,
                           tokenizer_path=args.tokenizer, seed=args.seed, workers=args.workers)
    print(json.dumps(summary))


if __name__ == "__main__":
    main()
