"""Audit a reproducible random sample for heuristic issues and near-duplicate prompts."""
import argparse
import csv
import json
import random
from collections import Counter, defaultdict
from pathlib import Path

from common import read_jsonl
from quality import validation_errors


def main(args):
    train = read_jsonl(Path(args.data) / 'train.jsonl')
    extra = read_jsonl(Path(args.data) / 'extra_real.jsonl')
    validation = read_jsonl(Path(args.data) / 'validation.jsonl')
    test = read_jsonl(Path(args.data) / 'test.jsonl')
    synthetic = read_jsonl(args.synthetic)
    groups = defaultdict(list)
    for row in synthetic:
        groups[row.get('category', 'unknown')].append(row)
    rng = random.Random(args.seed)
    sampled = []
    for category in sorted(groups):
        population = groups[category]
        sampled.extend(rng.sample(population, min(args.sample_per_category, len(population))))
    reports = []
    by_category = defaultdict(Counter)
    for row in sampled:
        item = {key: row.get(key, '') for key in ('instruction', 'input', 'output')}
        known_prompts = [other['instruction'] + ' ' + other.get('input', '')
                         for other in train + extra + validation + test]
        known_prompts.extend(
            other['instruction'] + ' ' + other.get('input', '')
            for other in synthetic if other.get('id') != row.get('id')
        )
        errors = validation_errors(item, known_prompts,
                                  near_duplicate_threshold=args.near_duplicate_threshold)
        reports.append({
            'id': row.get('id', ''), 'category': row.get('category', ''),
            'instruction': row.get('instruction', ''), 'output': row.get('output', ''),
            'heuristic_flags': ';'.join(errors),
        })
        by_category[row.get('category', 'unknown')]['sampled'] += 1
        by_category[row.get('category', 'unknown')]['flagged'] += int(bool(errors))
        for error in errors:
            by_category[row.get('category', 'unknown')][f'flag:{error}'] += 1
    out = Path(args.output)
    out.mkdir(parents=True, exist_ok=True)
    with (out / 'synthetic_quality_sample.csv').open('w', encoding='utf-8', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(reports[0]) if reports else [])
        writer.writeheader()
        writer.writerows(reports)
    summary = {
        'seed': args.seed, 'sample_per_category': args.sample_per_category,
        'n_sampled': len(sampled), 'near_duplicate_threshold': args.near_duplicate_threshold,
        'flagged_rows': sum(bool(row['heuristic_flags']) for row in reports),
        'flagged_rate': (sum(bool(row['heuristic_flags']) for row in reports) / len(reports)) if reports else None,
        'by_category': {
            category: {
                **dict(counts),
                'flagged_rate': counts['flagged'] / counts['sampled'] if counts['sampled'] else None,
            }
            for category, counts in sorted(by_category.items())
        },
        'interpretation': (
            'Rates are flags from explicit schema, list-count, repeated-article, and prompt-similarity '
            'heuristics. They are not human-verified error rates and do not assess factual accuracy.'
        ),
    }
    (out / 'synthetic_quality_summary.json').write_text(
        json.dumps(summary, indent=2, ensure_ascii=False) + '\n', encoding='utf-8')
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--data', default='instruction_tuning/data')
    parser.add_argument('--synthetic', default='instruction_tuning/data/synthetic_clean.jsonl')
    parser.add_argument('--output', default='instruction_tuning/quality_audit_corrected')
    parser.add_argument('--sample-per-category', type=int, default=20)
    parser.add_argument('--seed', type=int, default=7321)
    parser.add_argument('--near-duplicate-threshold', type=float, default=0.93)
    main(parser.parse_args())
