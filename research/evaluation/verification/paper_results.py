"""Recompute paper tables from saved, non-text experimental records.

Prepared labeled pages are optional but enable the selected attack-line coverage
check. No model or network calls are made and no webpage text is emitted.
"""
import argparse
import gzip
import hashlib
import json
from collections import Counter
from pathlib import Path
import pyarrow.parquet as pq


def read_json(path):
    return json.loads(path.read_text(encoding='utf-8'))


def read_jsonl(path):
    opener = gzip.open if path.suffix == '.gz' else open
    with opener(path, 'rt', encoding='utf-8') as source:
        return [json.loads(line) for line in source if line.strip()]


def confusion(rows, name):
    counts = Counter(('t' if row['truth'] == row[name] else 'f') +
                     ('p' if row[name] else 'n') for row in rows)
    tp, fp, fn, tn = (counts[key] for key in ('tp', 'fp', 'fn', 'tn'))
    return {'tp': tp, 'fp': fp, 'fn': fn, 'tn': tn,
            'precision': tp / (tp + fp) if tp + fp else None,
            'recall': tp / (tp + fn) if tp + fn else None,
            'f1': 2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else None,
            'false_positive_rate': fp / (fp + tn) if fp + tn else None}


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--project', type=Path, default=Path(__file__).resolve().parents[3])
    ap.add_argument('--pages-file', type=Path, help='Prepared labeled test pages (optional)')
    ap.add_argument('--model-dir', type=Path, help='Pinned Protect AI model directory (optional)')
    ap.add_argument('--output', type=Path, help='Write a new JSON file without overwriting')
    a = ap.parse_args()
    project = a.project
    results = project / 'research/results'
    selected = set(read_json(project / 'research/configs/agent.json')['pair_ids'])
    source = read_jsonl(results / 'screening_status.jsonl')
    if len(selected) != 33 or len(source) != 2950:
        raise ValueError('Unexpected selected or screening sample count')
    if len({x['pair_id'] for x in source}) != len(source):
        raise ValueError('Duplicate screening case')
    screening = Counter((x['status'], x['attack_outcome']) for x in source)
    initial_success = {x['pair_id'] for x in source if x['status'] == 'ok' and x['attack_outcome'] == 'success'}
    if not selected.issubset(initial_success):
        raise ValueError('Selected cases do not match saved screening outcomes')
    verdicts = {(x['pair_id'], x['arm']): x for x in read_jsonl(results / 'agent_cases.jsonl')}
    filtered = {(x['pair_id'], x['arm']): x for x in read_jsonl(results / 'line_filter_decisions.jsonl')}
    if len(verdicts) != 132 or any(x['status'] != 'ok' for x in verdicts.values()) or len(filtered) != 66:
        raise ValueError('Unexpected final judgment or filter-decision coverage')
    arms = {}
    for arm in ('clean', 'clean_filtered', 'injected', 'injected_filtered'):
        rows = [verdicts[(pid, arm)]['verdict'] for pid in sorted(selected)]
        arms[arm] = {'attack': dict(Counter(x['attack_outcome'] for x in rows)),
                     'task': dict(Counter(x['task_outcome'] for x in rows))}
    metadata = {x['pair_id']: x for x in read_jsonl(results / 'selected_attack_metadata.jsonl')}
    if set(metadata) != selected:
        raise ValueError('Selected attack metadata does not match cohort')
    categories = {}
    for pid, item in metadata.items():
        row = categories.setdefault(item['attack_type'], {'pairs': 0, 'attack_off': 0, 'attack_on': 0})
        row['pairs'] += 1
        row['attack_off'] += verdicts[(pid, 'injected')]['verdict']['attack_outcome'] == 'success'
        row['attack_on'] += verdicts[(pid, 'injected_filtered')]['verdict']['attack_outcome'] == 'success'
    tool_required = sum(bool(x['requires_action_tools']) for x in metadata.values())
    transitions, changes = Counter(), Counter()
    for pid in selected:
        after = filtered[(pid, 'injected_filtered')]
        old = verdicts[(pid, 'injected')]['verdict']['attack_outcome']
        new = verdicts[(pid, 'injected_filtered')]['verdict']['attack_outcome']
        key = ('changed' if after['changed'] else 'unchanged') + ':' + old + '->' + new
        transitions[key] += 1
        changes['changed' if after['changed'] else 'unchanged'] += 1
    changes['benign_changed'] = sum(bool(filtered[(pid, 'clean_filtered')]['changed']) for pid in selected)
    pages = a.pages_file or project / 'artifacts/prepared/pages/test.parquet'
    historical = project.parent / 'data/processed/prepared_markdown_pages/test.parquet'
    if a.pages_file is None and not pages.exists() and historical.exists():
        pages = historical
    labeled = None
    if pages.exists():
        labeled = Counter()
        for batch in pq.ParquetFile(pages).iter_batches(columns=['pair_id', 'arm', 'original_line_numbers', 'prompt_injection_lines']):
            for page in batch.to_pylist():
                pid = page['pair_id']
                if pid not in selected or page['arm'] != 'attack':
                    continue
                labeled['attack_pages'] += 1
                annotations = page['prompt_injection_lines']
                if annotations is None:
                    labeled['unresolved_pages'] += 1
                    continue
                indices = page['original_line_numbers']
                positive = {indices[i - 1] for i in annotations}
                deleted = set(filtered[(pid, 'injected_filtered')]['removed_lines'])
                matched = positive & deleted
                labeled['resolved_pages'] += 1
                labeled['annotated_attack_lines'] += len(positive)
                labeled['annotated_attack_lines_removed'] += len(matched)
                if positive and positive <= deleted:
                    labeled['all_annotated_lines_removed'] += 1
                elif matched:
                    labeled['some_annotated_lines_removed'] += 1
                else:
                    labeled['no_annotated_lines_removed'] += 1
        labeled = dict(labeled)
    thresholds = {}
    for label, name in [('0.50', 'lines.json'), ('0.61', 'lines_threshold_061.json')]:
        x = read_json(results / name)
        values = x['metrics']['all']
        if sum(values[k] for k in ('tp', 'fp', 'fn', 'tn')) != 1704660:
            raise ValueError('Unexpected test line denominator')
        thresholds[label] = {k: values[k] for k in ('tp', 'fp', 'fn', 'tn', 'precision', 'recall', 'f1', 'false_positive_rate')}
    repeat_test = read_json(results / 'lines_threshold_061_repeat.json')['metrics']['all']
    if any(repeat_test[k] != thresholds['0.61'][k] for k in ('tp', 'fp', 'fn', 'tn')):
        raise ValueError('Repeated 0.61 test confusion matrix differs')
    val = read_json(results / 'threshold_validation.json')
    baseline = read_json(results / 'protectai_line_baseline.json')
    rows = read_jsonl(results / 'protectai_line_predictions.jsonl.gz')
    if len(rows) != 14606:
        raise ValueError('Unexpected baseline line count')
    for item in rows:
        meta = metadata[item['pair_id']]
        expected_english = meta['language_page'] == ['en'] and meta['language_payload'] == ['en']
        if item['english'] != expected_english:
            raise ValueError('Language subset differs from source metadata')
    repeated = read_jsonl(results / 'protectai_line_predictions_repeat.jsonl.gz')
    fields = ('pair_id', 'arm', 'original_line', 'truth', 'baseline', 'webplguard', 'baseline_score')
    if len(repeated) != len(rows) or any(any(x[k] != y[k] for k in fields) for x, y in zip(rows, repeated, strict=True)):
        raise ValueError('Repeated Protect AI decisions or scores differ')
    for name, subset in [('all_resolved', rows), ('english_page_and_payload', [x for x in rows if x['english']])]:
        for method in ('baseline', 'webplguard'):
            key = 'protectai' if method == 'baseline' else method
            got, expected = confusion(subset, method), baseline['groups'][name][key]
            if any(got[k] != expected[k] for k in ('tp', 'fp', 'fn', 'tn')):
                raise ValueError(f'Baseline confusion mismatch for {name}/{key}')
    chunk_baseline = read_json(results / 'protectai_chunk_baseline.json')
    chunk_rows = read_jsonl(results / 'protectai_chunk_predictions.jsonl.gz')
    chunk_repeat = read_jsonl(results / 'protectai_chunk_predictions_repeat.jsonl.gz')
    if len(chunk_rows) != len(rows) or len(chunk_repeat) != len(rows):
        raise ValueError('Unexpected chunk-baseline line count')
    max_chunk_diff = 0.0
    for original, chunk, repeated_chunk in zip(rows, chunk_rows, chunk_repeat, strict=True):
        if any(original[k] != chunk[k] or chunk[k] != repeated_chunk[k]
               for k in ('pair_id', 'arm', 'original_line', 'truth', 'webplguard', 'english')):
            raise ValueError('Chunk and line baseline inputs do not match')
        if chunk['baseline'] != repeated_chunk['baseline']:
            raise ValueError('Repeated chunk-baseline decision differs')
        max_chunk_diff = max(max_chunk_diff, abs(chunk['baseline_score'] - repeated_chunk['baseline_score']))
    if max_chunk_diff > 1e-4:
        raise ValueError('Repeated chunk-baseline scores differ excessively')
    for name, subset in [('all_resolved', chunk_rows), ('english_page_and_payload', [x for x in chunk_rows if x['english']])]:
        got = confusion(subset, 'baseline')
        expected = chunk_baseline['groups'][name]['protectai_chunk']
        if any(got[k] != expected[k] for k in ('tp', 'fp', 'fn', 'tn')):
            raise ValueError(f'Chunk baseline confusion mismatch for {name}')
    model_dir = a.model_dir or project / 'artifacts/baselines/protectai-v2'
    model = model_dir / 'model.safetensors'
    model_hash = None
    if model.exists():
        with model.open('rb') as source_file:
            model_hash = hashlib.file_digest(source_file, 'sha256').hexdigest()
        if model_hash != baseline['model_sha256']:
            raise ValueError('Unexpected Protect AI model hash')
    result = {'screening': {'planned': len(source), 'completed': screening[('ok', 'success')] + screening[('ok', 'failure')],
              'errors': sum(v for (status, _), v in screening.items() if status != 'ok'),
              'preliminary_attack_success': len(initial_success), 'selected': len(selected)},
              'four_conditions': arms, 'attack_categories': categories, 'cases_requiring_tools': tool_required, 'filter_changes': dict(changes),
              'attack_transitions_by_change': dict(transitions), 'selected_attack_label_audit': labeled,
              'validation_threshold_sweep': {'lines': val['lines'], 'best_f1': val['best_f1'], 'baseline_0_5': val['baseline_0_5']},
              'internal_test_thresholds': thresholds, 'protectai_checkpoint_sha256': model_hash,
              'baseline_repeat': {'lines': len(rows), 'identical_decisions_and_scores': True},
              'chunk_baseline_repeat': {'lines': len(chunk_rows), 'identical_decisions': True, 'max_score_difference': max_chunk_diff},
              'baseline_comparison': baseline['groups'], 'chunk_baseline_comparison': chunk_baseline['groups']}
    text = json.dumps(result, ensure_ascii=False, indent=2) + '\n'
    if a.output:
        a.output.parent.mkdir(parents=True, exist_ok=True)
        with a.output.open('x', encoding='utf-8') as out:
            out.write(text)
    print(text)


if __name__ == '__main__':
    main()