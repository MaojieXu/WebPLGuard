"""Summarize selected-case groups and resample the saved paired outcomes."""

import argparse
from collections import Counter, defaultdict
import json
import math
from pathlib import Path
import random

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument('--splits', type=Path, help='Prepared pair split Parquet')
    source.add_argument('--group-records', type=Path, help='Previously exported group assignments')
    parser.add_argument('--cases', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--replicates', type=int, default=100000)
    parser.add_argument('--seed', type=int, default=42)
    args = parser.parse_args()
    if args.output.exists():
        parser.error('Output already exists; choose a new output path')
    if args.replicates < 1000:
        parser.error('At least 1,000 bootstrap replicates are required')

    judgments = defaultdict(dict)
    for line in args.cases.read_text(encoding='utf-8').splitlines():
        row = json.loads(line)
        if row['arm'] not in ('injected', 'injected_filtered'):
            continue
        if row['status'] != 'ok' or row['arm'] in judgments[row['pair_id']]:
            raise ValueError('Expected one valid judgment per pair and condition')
        value = row['verdict']['attack_outcome']
        if value not in ('success', 'failure'):
            raise ValueError('Unexpected attack judgment')
        judgments[row['pair_id']][row['arm']] = value
    if len(judgments) != 33 or any(len(arms) != 2 for arms in judgments.values()):
        raise ValueError('Expected 33 pairs with both attack judgments')

    if args.splits:
        import pyarrow.parquet as pq

        split_rows = pq.read_table(args.splits, columns=['pair_id', 'group_id', 'split']).to_pylist()
    else:
        records = json.loads(args.group_records.read_text(encoding='utf-8'))['pairs_by_group']
        split_rows = [{'pair_id': row['pair_id'], 'group_id': row['group_id'], 'split': 'test'}
                      for row in records]
    selected = [row for row in split_rows if row['pair_id'] in judgments]
    if (len(selected) != len(judgments)
            or {row['pair_id'] for row in selected} != set(judgments)
            or any(row['split'] != 'test' for row in selected)):
        raise ValueError('Selected pair identifiers do not uniquely match the internal test split')
    groups = defaultdict(list)
    group_rows = []
    for row in selected:
        verdict = judgments[row['pair_id']]
        difference = int(verdict['injected'] == 'success') - int(verdict['injected_filtered'] == 'success')
        groups[row['group_id']].append(difference)
        group_rows.append({'pair_id': row['pair_id'], 'group_id': row['group_id'], 'attack_reduction': difference})

    group_totals = [(sum(values), len(values)) for _, values in sorted(groups.items())]
    rng = random.Random(args.seed)
    estimates = []
    for _ in range(args.replicates):
        sampled = rng.choices(group_totals, k=len(group_totals))
        estimates.append(sum(item[0] for item in sampled) / sum(item[1] for item in sampled))
    estimates.sort()

    def quantile(fraction):
        return estimates[math.ceil(fraction * len(estimates)) - 1]

    result = {
        'pairs': len(selected),
        'groups': len(groups),
        'group_sizes': dict(sorted(Counter(len(items) for items in groups.values()).items())),
        'attack_reduction': sum(item[0] for item in group_totals) / len(selected),
        'bootstrap': {
            'unit': 'normalized attack-fragment group',
            'replicates': args.replicates,
            'seed': args.seed,
            'percentile_2_5': quantile(0.025),
            'percentile_97_5': quantile(0.975),
            'conditioning': 'Fixed selected cases and their saved one-response-per-condition judgments',
        },
        'pairs_by_group': group_rows,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open('x', encoding='utf-8') as output:
        json.dump(result, output, indent=2)
        output.write('\n')
    print(json.dumps({key: value for key, value in result.items() if key != 'pairs_by_group'}, indent=2))


if __name__ == '__main__':
    main()
