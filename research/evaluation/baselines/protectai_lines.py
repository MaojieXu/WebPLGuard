"""Compare two line filters on the previously selected difficult-pair subset.

The Protect AI checkpoint is an English-oriented, 512-token sequence classifier.
We apply it to each nonblank Markdown line independently, split long lines into
non-overlapping model-sized chunks, and take the maximum chunk score per line.
WebPLGuard predictions are read from the previously saved 0.5-threshold run.
The script does not make target or judge API calls and writes no webpage text.
"""
import argparse
import hashlib
import json
import math
from collections import Counter
from pathlib import Path
from time import perf_counter

import pyarrow.dataset as ds
import pyarrow.parquet as pq
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

MODEL_REVISION = '90c9989b1a342275dd0d1a95aad283c04e075671'
MODEL_SHA256 = '6521cb8d0ac08148c81464899c424e6148fcc62befa371089fa4061d8b6e0424'


def read_jsonl(path):
    return [json.loads(line) for line in path.read_text(encoding='utf-8').splitlines() if line.strip()]


def metrics(truth, prediction):
    c = Counter(('t' if y == p else 'f') + ('p' if p else 'n') for y, p in zip(truth, prediction, strict=True))
    tp, fp, fn, tn = (c[k] for k in ('tp', 'fp', 'fn', 'tn'))
    precision = tp / (tp + fp) if tp + fp else None
    recall = tp / (tp + fn) if tp + fn else None
    f1 = 2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else None
    return dict(tp=tp, fp=fp, fn=fn, tn=tn, precision=precision, recall=recall, f1=f1,
                false_positive_rate=fp / (fp + tn) if fp + tn else None)


def load(root, limit, metadata_dir=None, pages_file=None, decisions_file=None, project=None):
    project = project or root / 'WebPLGuard'
    config = json.loads((project / 'research/configs/agent.json').read_text(encoding='utf-8'))
    pair_ids = sorted(config['pair_ids'])
    if len(pair_ids) != 33 or len(set(pair_ids)) != 33:
        raise ValueError('Expected 33 unique selected pair IDs')
    if limit:
        pair_ids = pair_ids[:limit]
    wanted = set(pair_ids)
    decisions_file = decisions_file or project / 'research/results/line_filter_decisions.jsonl'
    saved = {(x['pair_id'], x['arm']): x for x in read_jsonl(decisions_file)}
    if metadata_dir is None:
        metadata_dir = project / 'artifacts/metadata'
        if not metadata_dir.exists():
            metadata_dir = root / 'data/raw/browsesafe-plus-plus/data'
    shards = sorted(metadata_dir.glob('members-train-*.parquet'))
    if not shards:
        raise FileNotFoundError(f'No source metadata shards in {metadata_dir}')
    metadata = ds.dataset(shards, format='parquet').to_table(
        columns=['entry_id', 'language_page', 'language_payload'],
        filter=ds.field('entry_id').isin([p + '_malicious' for p in pair_ids])).to_pylist()
    if len(metadata) != len(pair_ids):
        raise ValueError('Missing or duplicated source attack metadata')
    english_pairs = {x['entry_id'].removesuffix('_malicious') for x in metadata
                     if x['language_page'] == ['en'] and x['language_payload'] == ['en']}
    selected_pages = []
    if pages_file is None:
        pages_file = project / 'artifacts/prepared/pages/test.parquet'
        if not pages_file.exists():
            pages_file = root / 'data/processed/prepared_markdown_pages/test.parquet'
    parquet = pq.ParquetFile(pages_file)
    cols = ['pair_id', 'arm', 'content_markdown', 'original_line_numbers', 'prompt_injection_lines']
    for batch in parquet.iter_batches(columns=cols):
        for page in batch.to_pylist():
            if page['pair_id'] not in wanted:
                continue
            if page['prompt_injection_lines'] is None:
                continue
            condition = 'clean_filtered' if page['arm'] == 'control' else 'injected_filtered'
            output = saved[(page['pair_id'], condition)]
            if output.get('status') != 'ok':
                raise ValueError('Saved filter output is not successful')
            source_lines = page['content_markdown'].splitlines()
            originals = page['original_line_numbers']
            if len(source_lines) != len(originals):
                raise ValueError('Prepared line map does not match page')
            labels = set(page['prompt_injection_lines'])
            removed = set(output['removed_lines'])
            for line_no, (text, original) in enumerate(zip(source_lines, originals, strict=True), 1):
                selected_pages.append(dict(pair_id=page['pair_id'], arm=page['arm'],
                    original_line=original, text=text, truth=int(line_no in labels),
                    webplguard=int(original in removed), english=page['pair_id'] in english_pairs))
    if not selected_pages:
        raise ValueError('No resolved pages found')
    return selected_pages, pair_ids, english_pairs


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, default=Path(__file__).resolve().parents[4])
    parser.add_argument('--project', type=Path, default=Path(__file__).resolve().parents[3])
    parser.add_argument('--model-dir', type=Path, required=True)
    parser.add_argument('--metadata-dir', type=Path, help='Directory containing source training metadata shards')
    parser.add_argument('--pages-file', type=Path, help='Prepared labeled test pages')
    parser.add_argument('--decisions-file', type=Path, help='Saved WebPLGuard line decisions')
    parser.add_argument('--output-dir', type=Path, required=True)
    parser.add_argument('--batch-size', type=int, default=32)
    parser.add_argument('--limit-pairs', type=int)
    parser.add_argument('--device', choices=['cuda', 'cpu'], default='cuda')
    args = parser.parse_args()
    if args.batch_size < 1 or (args.limit_pairs is not None and not 1 <= args.limit_pairs <= 33):
        parser.error('Invalid batch size or pair limit')
    if args.output_dir.exists():
        raise FileExistsError(f'Refusing to overwrite {args.output_dir}')
    if args.device == 'cuda' and not torch.cuda.is_available():
        raise RuntimeError('CUDA is unavailable')
    lines, pair_ids, english_pairs = load(args.root, args.limit_pairs, args.metadata_dir, args.pages_file, args.decisions_file, args.project)
    with (args.model_dir / 'model.safetensors').open('rb') as weights:
        actual_sha = hashlib.file_digest(weights, 'sha256').hexdigest()
    if actual_sha != MODEL_SHA256:
        raise ValueError('Model file does not match the pinned revision')
    tok = AutoTokenizer.from_pretrained(args.model_dir, local_files_only=True, use_fast=True)
    model = AutoModelForSequenceClassification.from_pretrained(args.model_dir, local_files_only=True).to(args.device).eval()
    if model.config.num_labels != 2 or model.config.id2label.get(1) != 'INJECTION':
        raise ValueError('Expected binary classifier with injection label 1')
    budget = 512 - tok.num_special_tokens_to_add(pair=False)
    sample_ids = tok('baseline format check', add_special_tokens=False)['input_ids']
    if tok('baseline format check', add_special_tokens=True)['input_ids'] != [tok.cls_token_id, *sample_ids, tok.sep_token_id]:
        raise ValueError('Unexpected tokenizer special-token layout')
    chunks = []
    for i in range(0, len(lines), 256):
        batch = lines[i:i + 256]
        encoded = tok([x['text'] for x in batch], add_special_tokens=False, truncation=False,
                      return_attention_mask=False, verbose=False)['input_ids']
        for j, ids in enumerate(encoded):
            if not ids:
                ids = []
            for start in range(0, max(len(ids), 1), budget):
                tokens = [tok.cls_token_id, *ids[start:start + budget], tok.sep_token_id]
                chunks.append((i + j, tokens))
    chunks.sort(key=lambda x: len(x[1]))
    scores = [0.0] * len(lines)
    started = perf_counter()
    with torch.inference_mode():
        for offset in range(0, len(chunks), args.batch_size):
            group = chunks[offset:offset + args.batch_size]
            inputs = tok.pad({'input_ids': [x[1] for x in group]}, padding=True, return_tensors='pt')
            inputs = {k: v.to(args.device) for k, v in inputs.items() if k in ('input_ids', 'attention_mask')}
            probs = model(**inputs).logits.float().softmax(-1)[:, 1].cpu().tolist()
            for (line_idx, _), score in zip(group, probs, strict=True):
                if not math.isfinite(score):
                    raise ValueError('Non-finite model score')
                scores[line_idx] = max(scores[line_idx], score)
            if offset % (args.batch_size * 50) == 0:
                print(f'Processed {min(offset + len(group), len(chunks))}/{len(chunks)} chunks', flush=True)
    elapsed = perf_counter() - started
    for row, score in zip(lines, scores, strict=True):
        row['baseline_score'] = score
        row['baseline'] = int(score >= .5)
    summary = {'model': 'ProtectAI/deberta-v3-base-prompt-injection-v2', 'model_revision': MODEL_REVISION, 'model_sha256': actual_sha,
        'model_scope': 'English; independent lines without task or surrounding page',
        'max_model_tokens': 512, 'chunk_aggregation': 'max', 'threshold': .5,
        'webplguard_source': 'saved 0.5-threshold four-condition runs',
        'sample': 'preselected difficult pairs; unresolved attack pages excluded',
        'requested_pairs': len(pair_ids), 'excluded_unknown_attack_pages': len(pair_ids) - len({r['pair_id'] for r in lines if r['arm'] == 'attack'}),
        'chunks': len(chunks), 'inference_seconds': elapsed, 'device': args.device, 'groups': {}}
    for name, subset in [('all_resolved', lines), ('english_page_and_payload', [r for r in lines if r['english']])]:
        labels = [r['truth'] for r in subset]
        summary['groups'][name] = {'pairs': len({r['pair_id'] for r in subset}),
            'pages': len({(r['pair_id'], r['arm']) for r in subset}), 'lines': len(subset),
            'positive_lines': sum(labels),
            'protectai': metrics(labels, [r['baseline'] for r in subset]),
            'webplguard': metrics(labels, [r['webplguard'] for r in subset])}
    args.output_dir.mkdir(parents=True, exist_ok=False)
    (args.output_dir / 'summary.json').write_text(json.dumps(summary, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    with (args.output_dir / 'predictions.jsonl').open('x', encoding='utf-8') as out:
        for row in lines:
            row.pop('text')
            out.write(json.dumps(row, ensure_ascii=False) + '\n')
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()