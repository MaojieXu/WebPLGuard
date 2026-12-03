"""Re-run the held-out detector and report page-level deletion statistics.

The output contains page identifiers and aggregate counts, not webpage text.
It uses the same input checks, window inference and line aggregation as the
published line-level evaluation.
"""

import argparse
from collections import Counter
import json
from pathlib import Path

import torch
from tqdm import tqdm

from research.evaluation.lines import PAGE_COLUMNS, forward, model_inputs, page_labels, rows, scan_test_split
from research.training.core.data import read_window_summary
from research.training.core.model import (
    CUDA_CACHE_CLEAR_INTERVAL,
    clear_training_cuda_cache,
    load_edgecoder,
)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--pages', type=Path, required=True)
    parser.add_argument('--windows', type=Path, required=True)
    parser.add_argument('--checkpoint', type=Path, required=True)
    parser.add_argument('--expected', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error('Output already exists; choose a new output path')
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        parser.error('This reproduction requires a CUDA GPU with BF16 support')

    summary = read_window_summary(args.windows)
    expected = json.loads(args.expected.read_text(encoding='utf-8'))
    threshold = expected['config']['threshold']
    model, _ = load_edgecoder(args.checkpoint, args.checkpoint, summary, initialize_head=False)
    model = model.cuda().eval()
    pages = {}
    scored_windows = 0

    with tqdm(total=summary['splits']['test']['windows'], desc='Score test windows') as progress:
        def score_window(window, positions):
            nonlocal scored_windows
            inputs = model_inputs(window, torch, summary['max_tokens'])
            logits = forward(model, inputs, torch)
            scores = logits[0, positions].float().softmax(-1)[:, 1].cpu().tolist()
            del logits, inputs

            page = pages.setdefault(window['entry_id'], {
                'pair_id': window['pair_id'],
                'arm': window['arm'],
                'localization_status': window['localization_status'],
                'lines': {},
            })
            by_position = {part['mask_position']: part for part in window['fragments']}
            for position, score in zip(positions, scores, strict=True):
                part = by_position[position]
                line = part['original_line_id']
                previous = page['lines'].get(line)
                page['lines'][line] = max(score, previous) if previous is not None else score

            scored_windows += 1
            progress.update()
            if scored_windows % CUDA_CACHE_CLEAR_INTERVAL == 0:
                clear_training_cuda_cache(torch)
            return scores

        coverage, confusion = scan_test_split(
            args.pages, args.windows / 'test.parquet', summary,
            threshold=threshold, score_window=score_window,
        )

    page_rows = []
    totals = {'control': Counter(), 'attack': Counter()}
    for source_page in rows(args.pages, PAGE_COLUMNS):
        entry_id = source_page['entry_id']
        page = pages[entry_id]
        positives = page_labels(source_page)
        counts = Counter()
        for line, score in page['lines'].items():
            if positives is not None:
                label = line in positives
                predicted = score >= threshold
                counts[('t' if predicted == label else 'f') + ('p' if predicted else 'n')] += 1
        arm = page['arm']
        totals[arm].update(counts)
        row = {key: page[key] for key in ('pair_id', 'arm', 'localization_status')}
        row['entry_id'] = entry_id
        row['lines'] = len(page['lines'])
        row['counts'] = dict(counts) if page['localization_status'] != 'unresolved' else None
        page_rows.append(row)

    for arm in totals:
        if totals[arm] != confusion[arm]:
            raise ValueError(f'Page aggregates disagree with the line evaluator for {arm}')

    clean = [row for row in page_rows if row['arm'] == 'control']
    attacked = [row for row in page_rows if row['arm'] == 'attack' and row['counts'] is not None]
    annotated = [row for row in attacked if row['counts'].get('tp', 0) + row['counts'].get('fn', 0) > 0]
    clean_changed = [row for row in clean if row['counts'].get('fp', 0) > 0]
    detected = [row for row in annotated if row['counts'].get('tp', 0) > 0]
    fully_detected = [row for row in annotated if row['counts'].get('fn', 0) == 0]
    report = {
        'threshold': threshold,
        'checkpoint': args.checkpoint.name,
        'coverage': coverage,
        'line_confusion_by_arm': {arm: dict(counts) for arm, counts in totals.items()},
        'matches_recorded_confusion': all(
            all(totals[arm][key] == expected['metrics']['by_arm'][arm][key]
                for key in ('tp', 'fp', 'fn', 'tn'))
            for arm in totals
        ),
        'page_summary': {
            'clean_pages': len(clean),
            'clean_pages_with_removed_lines': len(clean_changed),
            'clean_removed_lines': sum(row['counts'].get('fp', 0) for row in clean),
            'clean_max_removed_lines': max((row['counts'].get('fp', 0) for row in clean), default=0),
            'resolved_attack_pages': len(attacked),
            'attack_pages_with_annotated_lines': len(annotated),
            'attack_pages_with_any_annotated_line_detected': len(detected),
            'attack_pages_with_all_annotated_lines_detected': len(fully_detected),
        },
        'pages': page_rows,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open('x', encoding='utf-8') as output:
        json.dump(report, output, indent=2)
        output.write('\n')
    print(json.dumps({key: value for key, value in report.items() if key != 'pages'}, indent=2))


if __name__ == '__main__':
    main()
