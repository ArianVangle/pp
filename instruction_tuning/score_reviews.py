"""Summarize paired human preferences after both blinded forms are complete."""
import argparse
import csv
import json
from collections import Counter, defaultdict
from pathlib import Path

from sklearn.metrics import cohen_kappa_score


def read(path):
    with Path(path).open(encoding='utf-8', newline='') as stream:
        return list(csv.DictReader(stream))


def main(args):
    a, b, key_rows = read(args.reviewer_a), read(args.reviewer_b), read(args.key)
    if not key_rows:
        raise ValueError('No non-identical pairs are present in the human review forms.')
    key = {row['item_id']: row for row in key_rows}
    ra, rb = {r['item_id']: r for r in a}, {r['item_id']: r for r in b}
    if set(ra) != set(rb) or set(ra) != set(key):
        raise ValueError('The two review forms and answer key must contain the same item IDs.')
    if any(not r['preferred'].strip().upper() in {'A', 'B', 'TIE'} for r in a + b):
        raise ValueError('Every preference must be A, B, or TIE.')
    labels = sorted(key)
    agreement = sum(ra[i]['preferred'].strip().upper() == rb[i]['preferred'].strip().upper() for i in labels) / len(labels)
    kappa = cohen_kappa_score([ra[i]['preferred'].strip().upper() for i in labels],
                              [rb[i]['preferred'].strip().upper() for i in labels])
    results = defaultdict(lambda: defaultdict(Counter))
    for reviewer, rows in (('A', ra), ('B', rb)):
        for item_id, row in rows.items():
            choice = row['preferred'].strip().upper()
            answer_key = key[item_id]
            winner = answer_key['variant_A'] if choice == 'A' else answer_key['variant_B'] if choice == 'B' else 'tie'
            results[answer_key['comparison_code']][reviewer][winner] += 1
    pair_summary = {}
    if args.pair_summary and Path(args.pair_summary).exists():
        pair_summary = json.loads(Path(args.pair_summary).read_text(encoding='utf-8'))
    auto_ties = pair_summary.get('auto_ties_by_comparison', {})
    for code, count in auto_ties.items():
        results[code]['A']['tie'] += int(count)
        results[code]['B']['tie'] += int(count)
    output = {
        'n_comparisons': len(labels) + sum(int(count) for count in auto_ties.values()),
        'n_human_reviewed_nonidentical_pairs': len(labels),
        'n_auto_tied_identical_pairs': sum(int(count) for count in auto_ties.values()),
        'exact_agreement': agreement,
        'cohen_kappa': float(kappa),
        'preferences_by_comparison_and_reviewer': {
            code: {reviewer: dict(counts) for reviewer, counts in reviewers.items()}
            for code, reviewers in results.items()
        },
        'note': 'Preference counts are descriptive; they are not an automatic quality score or proof of generalization.',
    }
    Path(args.output).write_text(json.dumps(output, indent=2, ensure_ascii=False) + '\n', encoding='utf-8')
    print(json.dumps(output, indent=2, ensure_ascii=False))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--reviewer-a', required=True)
    parser.add_argument('--reviewer-b', required=True)
    parser.add_argument('--key', required=True)
    parser.add_argument('--output', default='instruction_tuning/review/summary.json')
    parser.add_argument('--pair-summary', default='instruction_tuning/review/review_generation_summary.json')
    main(parser.parse_args())
