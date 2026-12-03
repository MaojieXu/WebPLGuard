"""Recompute page-level counts from saved, non-text inference records."""

import argparse
from collections import Counter
import json
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--pages', type=Path, required=True)
    parser.add_argument('--lines', type=Path, required=True)
    args = parser.parse_args()
    report = json.loads(args.pages.read_text(encoding='utf-8'))
    expected = json.loads(args.lines.read_text(encoding='utf-8'))
    pages = report['pages']
    if len(pages) != 5900 or len({page['entry_id'] for page in pages}) != len(pages):
        raise ValueError('Expected 5,900 uniquely identified pages')

    clean = [page for page in pages if page['arm'] == 'control']
    attacked = [page for page in pages if page['arm'] == 'attack' and page['counts'] is not None]
    unresolved = [page for page in pages if page['counts'] is None]
    if len(clean) != 2950 or len(attacked) != 2894 or len(unresolved) != 56:
        raise ValueError('Unexpected clean, annotated, or unresolved page coverage')
    totals = {'control': Counter(), 'attack': Counter()}
    for page in pages:
        if page['counts'] is not None:
            if sum(page['counts'].values()) != page['lines']:
                raise ValueError(f"Incomplete line counts for {page['entry_id']}")
            totals[page['arm']].update(page['counts'])
    for arm in totals:
        if any(totals[arm][key] != expected['metrics']['by_arm'][arm][key]
               for key in ('tp', 'fp', 'fn', 'tn')):
            raise ValueError(f'Saved page counts disagree with the recorded line evaluation for {arm}')

    annotated = [page for page in attacked if page['counts'].get('tp', 0) + page['counts'].get('fn', 0) > 0]
    summary = {
        'clean_pages': len(clean),
        'clean_pages_with_removed_lines': sum(page['counts'].get('fp', 0) > 0 for page in clean),
        'clean_removed_lines': sum(page['counts'].get('fp', 0) for page in clean),
        'clean_max_removed_lines': max(page['counts'].get('fp', 0) for page in clean),
        'resolved_attack_pages': len(attacked),
        'attack_pages_with_annotated_lines': len(annotated),
        'attack_pages_with_any_annotated_line_detected': sum(page['counts'].get('tp', 0) > 0 for page in annotated),
        'attack_pages_with_all_annotated_lines_detected': sum(page['counts'].get('fn', 0) == 0 for page in annotated),
    }
    if summary != report['page_summary']:
        raise ValueError('Saved page summary disagrees with the page records')
    print(json.dumps(summary, indent=2))


if __name__ == '__main__':
    main()
