"""Apply recorded schema, local-format, and prompt-similarity checks to a corpus."""
import argparse
import json
from collections import Counter
from pathlib import Path

from common import read_jsonl, write_jsonl
from quality import validation_errors


def main(args):
    source = read_jsonl(args.source)
    train = read_jsonl(Path(args.data) / 'train.jsonl')
    known_prompts = [row['instruction'] + ' ' + row.get('input', '') for row in train]
    accepted, rejected = [], []
    counts = Counter()
    for row in source:
        candidate = {key: str(row.get(key, '')).strip() for key in ('instruction', 'input', 'output')}
        errors = validation_errors(candidate, known_prompts,
                                   near_duplicate_threshold=args.near_duplicate_threshold)
        if errors:
            rejected.append({'id': row.get('id', ''), 'category': row.get('category', ''),
                             'errors': errors})
            counts.update(errors)
            continue
        accepted.append(row)
        known_prompts.append(candidate['instruction'] + ' ' + candidate['input'])
    write_jsonl(args.output, accepted)
    report = {
        'source': args.source, 'source_rows': len(source),
        'accepted_rows': len(accepted), 'rejected_rows': len(rejected),
        'rejection_rate': len(rejected) / len(source) if source else None,
        'near_duplicate_threshold': args.near_duplicate_threshold,
        'rejection_reasons': dict(counts), 'rejected_examples': rejected,
        'interpretation': 'Automated heuristic exclusions; factual correctness still requires human review.',
    }
    Path(args.report).parent.mkdir(parents=True, exist_ok=True)
    Path(args.report).write_text(json.dumps(report, indent=2, ensure_ascii=False) + '\n',
                                 encoding='utf-8')
    print(json.dumps({key: value for key, value in report.items() if key != 'rejected_examples'},
                     indent=2, ensure_ascii=False))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--source', default='instruction_tuning/data/synthetic.jsonl')
    parser.add_argument('--data', default='instruction_tuning/data')
    parser.add_argument('--output', default='instruction_tuning/data/synthetic_filtered.jsonl')
    parser.add_argument('--report', default='instruction_tuning/data/synthetic_filter_report.json')
    parser.add_argument('--near-duplicate-threshold', type=float, default=0.93)
    main(parser.parse_args())
