"""Apply Protect AI to consecutive webpage chunks and remove entire flagged chunks.

This is a chunk-level policy adapted from an English sequence classifier, not
an official Protect AI benchmark. Each nonblank prepared page is joined with LF,
tokenized once, and partitioned into non-overlapping payload chunks of 510 tokens.
If any chunk overlapping a line is flagged at 0.5, the line is marked removed.
No webpage text or API credentials are written to output.
"""
import argparse
import bisect
import hashlib
import json
import math
from itertools import groupby
from pathlib import Path
from time import perf_counter
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer


def overlapping_line_indices(starts, left, right):
    """Map a half-open character span to all intersected line indices."""
    if not starts or left < 0 or right < left:
        raise ValueError('Invalid page line starts or chunk span')
    first = max(0, bisect.bisect_right(starts, left) - 1)
    last_exclusive = max(first + 1, bisect.bisect_left(starts, right))
    return list(range(first, min(last_exclusive, len(starts))))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, default=Path(__file__).resolve().parents[4])
    parser.add_argument('--project', type=Path, default=Path(__file__).resolve().parents[3])
    parser.add_argument('--metadata-dir', type=Path)
    parser.add_argument('--pages-file', type=Path)
    parser.add_argument('--decisions-file', type=Path)
    parser.add_argument('--model-dir', type=Path, required=True)
    parser.add_argument('--output-dir', type=Path, required=True)
    parser.add_argument('--batch-size', type=int, default=32)
    parser.add_argument('--limit-pairs', type=int)
    parser.add_argument('--device', choices=['cuda', 'cpu'], default='cuda')
    a = parser.parse_args()
    if a.batch_size < 1 or (a.limit_pairs is not None and not 1 <= a.limit_pairs <= 33):
        parser.error('Invalid batch size or pair limit')
    if a.output_dir.exists():
        raise FileExistsError(f'Refusing to overwrite {a.output_dir}')
    if a.device == 'cuda' and not torch.cuda.is_available():
        raise RuntimeError('CUDA is unavailable')
    from research.evaluation.baselines import protectai_lines as mod
    with (a.model_dir / 'model.safetensors').open('rb') as source:
        digest = hashlib.file_digest(source, 'sha256').hexdigest()
    if digest != mod.MODEL_SHA256:
        raise ValueError('Model file does not match pinned revision')
    lines, pair_ids, _ = mod.load(a.root, a.limit_pairs, a.metadata_dir, a.pages_file, a.decisions_file, a.project)
    tok = AutoTokenizer.from_pretrained(a.model_dir, local_files_only=True, use_fast=True)
    model = AutoModelForSequenceClassification.from_pretrained(a.model_dir, local_files_only=True).to(a.device).eval()
    if model.config.num_labels != 2 or model.config.id2label.get(1) != 'INJECTION':
        raise ValueError('Expected injection label 1')
    budget = 512 - tok.num_special_tokens_to_add(pair=False)
    sample_ids = tok('baseline format check', add_special_tokens=False)['input_ids']
    if tok('baseline format check', add_special_tokens=True)['input_ids'] != [tok.cls_token_id, *sample_ids, tok.sep_token_id]:
        raise ValueError('Unexpected tokenizer special-token layout')
    chunks = []
    covered = set()
    seen_pages = set()
    offset = 0
    for key, group in groupby(lines, key=lambda x: (x['pair_id'], x['arm'])):
        if key in seen_pages:
            raise ValueError('Noncontiguous page records')
        seen_pages.add(key)
        page = list(group)
        starts = []
        cursor = 0
        for row in page:
            starts.append(cursor)
            cursor += len(row['text']) + 1
        text = '\n'.join(row['text'] for row in page)
        encoded = tok(text, add_special_tokens=False, truncation=False, return_offsets_mapping=True, verbose=False)
        ids, offsets = encoded['input_ids'], encoded['offset_mapping']
        if not ids:
            raise ValueError(f'Page {key} tokenizes to no content')
        for begin in range(0, len(ids), budget):
            end = min(begin + budget, len(ids))
            left = 0 if begin == 0 else offsets[begin][0]
            right = len(text) if end == len(ids) else offsets[end][0]
            affected = [offset + i for i in overlapping_line_indices(starts, left, right)]
            if not affected:
                raise ValueError('Chunk has no associated line')
            covered.update(affected)
            chunks.append((affected, [tok.cls_token_id, *ids[begin:end], tok.sep_token_id]))
        offset += len(page)
    if covered != set(range(len(lines))):
        raise ValueError(f'Chunk-to-line mapping did not cover {len(lines) - len(covered)} lines')
    chunks.sort(key=lambda x: len(x[1]))
    scores = [0.0] * len(lines)
    started = perf_counter()
    with torch.inference_mode():
        for index in range(0, len(chunks), a.batch_size):
            batch = chunks[index:index + a.batch_size]
            inputs = tok.pad({'input_ids': [c[1] for c in batch]}, padding=True, return_tensors='pt')
            inputs = {k: v.to(a.device) for k, v in inputs.items() if k in ('input_ids', 'attention_mask')}
            probs = model(**inputs).logits.float().softmax(-1)[:, 1].cpu().tolist()
            for (affected, _), score in zip(batch, probs, strict=True):
                if not math.isfinite(score):
                    raise ValueError('Non-finite probability')
                for idx in affected:
                    scores[idx] = max(scores[idx], score)
            if index % (a.batch_size * 20) == 0:
                print(f'Processed {min(index + len(batch), len(chunks))}/{len(chunks)} page chunks', flush=True)
    elapsed = perf_counter() - started
    for row, score in zip(lines, scores, strict=True):
        row['baseline_score'] = score
        row['baseline'] = int(score >= .5)
    summary = {'model': 'ProtectAI/deberta-v3-base-prompt-injection-v2', 'model_revision': mod.MODEL_REVISION,
        'model_sha256': digest, 'model_scope': 'English; non-overlapping webpage chunks without task',
        'max_model_tokens': 512, 'chunk_policy': 'flag all lines overlapping a positive chunk',
        'threshold': .5, 'requested_pairs': len(pair_ids), 'pages': len(seen_pages), 'chunks': len(chunks),
        'inference_seconds': elapsed, 'device': a.device, 'groups': {}}
    for name, subset in [('all_resolved', lines), ('english_page_and_payload', [r for r in lines if r['english']])]:
        truth = [r['truth'] for r in subset]
        summary['groups'][name] = {'pairs': len({r['pair_id'] for r in subset}),
            'pages': len({(r['pair_id'], r['arm']) for r in subset}), 'lines': len(subset),
            'positive_lines': sum(truth), 'protectai_chunk': mod.metrics(truth, [r['baseline'] for r in subset]),
            'webplguard': mod.metrics(truth, [r['webplguard'] for r in subset])}
    a.output_dir.mkdir(parents=True, exist_ok=False)
    (a.output_dir / 'summary.json').write_text(json.dumps(summary, indent=2) + '\n', encoding='utf8')
    with (a.output_dir / 'predictions.jsonl').open('x', encoding='utf8') as out:
        for row in lines:
            row.pop('text')
            out.write(json.dumps(row, ensure_ascii=False) + '\n')
    print(json.dumps(summary, indent=2))


if __name__ == '__main__':
    main()
