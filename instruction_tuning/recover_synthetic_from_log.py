"""Rebuild accepted rows from preserved raw generation records after an interrupted run."""
import argparse
import json
from pathlib import Path

from common import GENERATOR_MODEL, GENERATOR_REVISION, read_jsonl, write_jsonl
from generate_synthetic import parse_array
from quality import validation_errors


def main(args):
    rows = read_jsonl(args.initial)
    train = read_jsonl(Path(args.data) / 'train.jsonl')
    known_prompts = [row['instruction'] + ' ' + row.get('input', '') for row in train + rows]
    next_id = max(
        (int(str(row.get('id', '')).rsplit('-', 1)[1]) for row in rows
         if str(row.get('id', '')).startswith('synthetic-')
         and str(row.get('id', '')).rsplit('-', 1)[1].isdigit()),
        default=-1,
    ) + 1
    recovered = 0
    for record in read_jsonl(args.log):
        if int(record.get('request', 0)) <= args.after_request:
            continue
        for item in parse_array(str(record.get('raw_output', ''))):
            if not isinstance(item, dict) or set(item) != {'instruction', 'input', 'output'}:
                continue
            candidate = {key: str(item.get(key, '')).strip() for key in ('instruction', 'input', 'output')}
            if validation_errors(candidate, known_prompts,
                                 near_duplicate_threshold=args.near_duplicate_threshold):
                continue
            rows.append({
                'id': f'synthetic-{next_id:05d}', **candidate,
                'category': record.get('category', 'unknown'), 'source': 'synthetic',
                'generation_request': int(record.get('request', 0)),
                'generation_seed': record.get('seed', args.legacy_seed),
                'generator_model': GENERATOR_MODEL, 'generator_revision': GENERATOR_REVISION,
            })
            next_id += 1
            recovered += 1
            known_prompts.append(candidate['instruction'] + ' ' + candidate['input'])
    write_jsonl(args.output, rows)
    print(json.dumps({
        'initial_rows': len(read_jsonl(args.initial)),
        'recovered_rows': recovered, 'output_rows': len(rows),
        'first_request_recovered': args.after_request + 1,
        'note': 'Recovered examples are reconstructed from preserved raw model outputs and rechecked with the recorded heuristic filter.',
    }, indent=2, ensure_ascii=False))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--initial', default='instruction_tuning/data/synthetic_filtered.jsonl')
    parser.add_argument('--log', default='instruction_tuning/data/synthetic_filtered_generation_log.jsonl')
    parser.add_argument('--data', default='instruction_tuning/data')
    parser.add_argument('--output', default='instruction_tuning/data/synthetic_filtered.jsonl')
    parser.add_argument('--after-request', type=int, default=384)
    parser.add_argument('--near-duplicate-threshold', type=float, default=0.93)
    parser.add_argument('--legacy-seed', type=int, default=1212,
                        help='Seed used for an interrupted generation batch whose per-row log did not record it.')
    main(parser.parse_args())
