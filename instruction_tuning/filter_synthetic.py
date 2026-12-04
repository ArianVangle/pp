"""Apply recorded schema, local-format, and prompt-similarity checks to a corpus."""
import argparse
import json
from collections import Counter
from pathlib import Path

from common import read_jsonl, write_jsonl
from quality import validation_errors


def main(args):
    output_path = Path(args.output)
    report_path = Path(args.report)
    if not args.overwrite and (output_path.exists() or report_path.exists()):
        raise FileExistsError(
            f'{output_path} or its report already exists; choose new paths or pass --overwrite.'
        )
    source = read_jsonl(args.source)
    train = read_jsonl(Path(args.data) / 'train.jsonl')
    extra = read_jsonl(Path(args.data) / 'extra_real.jsonl')
    validation = read_jsonl(Path(args.data) / 'validation.jsonl')
    test = read_jsonl(Path(args.data) / 'test.jsonl')
    known_prompts = [row['instruction'] + ' ' + row.get('input', '')
                     for row in train + extra + validation + test]
    accepted, rejected = [], []
    counts = Counter()
    for row in source:
        candidate = {key: row.get(key) for key in ('instruction', 'input', 'output')}
        errors = validation_errors(candidate, known_prompts,
                                   near_duplicate_threshold=args.near_duplicate_threshold)
        if errors:
            rejected.append({'id': row.get('id', ''), 'category': row.get('category', ''),
                             'errors': errors})
            counts.update(errors)
            continue
        candidate = {key: value.strip() for key, value in candidate.items()}
        accepted.append({**row, **candidate})
        known_prompts.append(candidate['instruction'] + ' ' + candidate['input'])
    write_jsonl(output_path, accepted)
    report = {
        'source': args.source, 'source_rows': len(source),
        'accepted_rows': len(accepted), 'rejected_rows': len(rejected),
        'rejection_rate': len(rejected) / len(source) if source else None,
        'near_duplicate_threshold': args.near_duplicate_threshold,
        'rejection_reasons': dict(counts), 'rejected_examples': rejected,
        'interpretation': 'Automated heuristic exclusions; factual correctness still requires human review.',
    }
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps(report, indent=2, ensure_ascii=False) + '\n',
                           encoding='utf-8')
    print(json.dumps({key: value for key, value in report.items() if key != 'rejected_examples'},
                     indent=2, ensure_ascii=False))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--source', default='instruction_tuning/data/synthetic.jsonl')
    parser.add_argument('--data', default='instruction_tuning/data')
    parser.add_argument('--output', default='instruction_tuning/data/synthetic_fresh_filtered.jsonl')
    parser.add_argument('--report', default='instruction_tuning/data/synthetic_fresh_filter_report.json')
    parser.add_argument('--near-duplicate-threshold', type=float, default=0.93)
    parser.add_argument('--overwrite', action='store_true')
    main(parser.parse_args())
