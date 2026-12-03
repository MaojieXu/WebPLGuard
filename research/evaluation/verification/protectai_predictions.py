"""Independently check saved Protect AI line scores against direct tokenization."""
import argparse
import json
from pathlib import Path
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root', type=Path, default=Path(__file__).resolve().parents[4])
    p.add_argument('--project', type=Path, default=Path(__file__).resolve().parents[3])
    p.add_argument('--metadata-dir', type=Path)
    p.add_argument('--pages-file', type=Path)
    p.add_argument('--decisions-file', type=Path)
    p.add_argument('--model-dir', type=Path, required=True)
    p.add_argument('--predictions', type=Path, required=True)
    a = p.parse_args()
    from research.evaluation.baselines import protectai_lines as mod
    lines, _, _ = mod.load(a.root, None, a.metadata_dir, a.pages_file, a.decisions_file, a.project)
    lookup = {(x['pair_id'], x['arm'], x['original_line']): x for x in lines}
    saved = [json.loads(x) for x in a.predictions.read_text(encoding='utf-8').splitlines() if x.strip()]
    if len(saved) != len(lines):
        raise ValueError('Prediction count does not match resolved line count')
    tok = AutoTokenizer.from_pretrained(a.model_dir, local_files_only=True, use_fast=True)
    model = AutoModelForSequenceClassification.from_pretrained(a.model_dir, local_files_only=True).cuda().eval()
    # Sample examples close to the classification threshold and from both labels.
    chosen = sorted(saved, key=lambda x: abs(x['baseline_score'] - .5))
    chosen += [x for x in saved if x['truth'] == 1][:20]
    max_error = 0.0
    checked = 0
    with torch.inference_mode():
        for row in chosen:
            item = lookup[(row['pair_id'], row['arm'], row['original_line'])]
            enc = tok(item['text'], return_tensors='pt', truncation=False, verbose=False)
            if enc['input_ids'].shape[1] > 512:
                continue
            enc = {k: v.cuda() for k, v in enc.items() if k in ('input_ids', 'attention_mask')}
            actual = float(model(**enc).logits.float().softmax(-1)[0, 1].cpu())
            max_error = max(max_error, abs(actual - row['baseline_score']))
            if (actual >= .5) != bool(row['baseline']):
                raise AssertionError('Direct tokenization changes a saved decision')
            checked += 1
            if checked >= 30:
                break
    if checked != 30 or max_error > 1e-4:
        raise AssertionError(f'Insufficient checks or numerical mismatch: {checked}, {max_error}')
    long_checked = 0
    with torch.inference_mode():
        for row in saved:
            item = lookup[(row['pair_id'], row['arm'], row['original_line'])]
            ids = tok(item['text'], add_special_tokens=False, truncation=False, verbose=False)['input_ids']
            if len(ids) <= 510:
                continue
            scores = []
            for start in range(0, len(ids), 510):
                one = torch.tensor([[tok.cls_token_id, *ids[start:start + 510], tok.sep_token_id]], device='cuda')
                scores.append(float(model(input_ids=one, attention_mask=torch.ones_like(one)).logits.float().softmax(-1)[0, 1].cpu()))
            actual = max(scores)
            max_error = max(max_error, abs(actual - row['baseline_score']))
            if (actual >= .5) != bool(row['baseline']):
                raise AssertionError('Long-line chunking changes a saved decision')
            long_checked += 1
            if long_checked >= 3:
                break
    if long_checked != 3 or max_error > 1e-4:
        raise AssertionError(f'Insufficient long-line checks or mismatch: {long_checked}, {max_error}')
    print(json.dumps({'checked_short_lines': checked, 'checked_long_lines': long_checked,
                      'max_abs_score_difference': max_error, 'decisions_match': True}))


if __name__ == '__main__':
    main()
