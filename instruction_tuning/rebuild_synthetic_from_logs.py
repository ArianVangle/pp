"""Rebuild a clean synthetic pool from preserved raw teacher outputs."""
import argparse
import json
from collections import Counter
from pathlib import Path

from common import GENERATOR_MODEL, GENERATOR_REVISION, read_jsonl, write_jsonl
from generate_synthetic import parse_array
from quality import validation_errors


def main(args):
    output_path = Path(args.output)
    report_path = Path(args.report)
    if not args.overwrite and (output_path.exists() or report_path.exists()):
        raise FileExistsError(
            f'{output_path} or its report already exists; choose new paths or pass --overwrite.'
        )
    data = Path(args.data)
    train = read_jsonl(data / 'train.jsonl')
    extra = read_jsonl(data / 'extra_real.jsonl')
    validation = read_jsonl(data / 'validation.jsonl')
    test = read_jsonl(data / 'test.jsonl')
    known_prompts = [row['instruction'] + ' ' + row.get('input', '')
                     for row in train + extra + validation + test]
    accepted = []
    counts = Counter()
    log_path = Path(args.log)

    for record in read_jsonl(log_path):
        candidates = parse_array(str(record.get('raw_output', '')))
        for item in candidates:
            if not isinstance(item, dict) or set(item) != {'instruction', 'input', 'output'}:
                counts['schema_fields'] += 1
                continue
            errors = validation_errors(item, known_prompts,
                                       near_duplicate_threshold=args.near_duplicate_threshold)
            if errors:
                counts.update(errors)
                continue
            candidate = {key: item[key].strip() for key in ('instruction', 'input', 'output')}
            seed = record.get('seed')
            accepted.append({
                'id': f'synthetic-{len(accepted):05d}', **candidate,
                'category': record.get('category', 'unknown'), 'source': 'synthetic',
                'generation_request': int(record.get('request', 0)),
                'generation_seed': seed,
                'generator_model': GENERATOR_MODEL,
                'generator_revision': GENERATOR_REVISION,
                'generation_log': log_path.name,
                'seed_provenance': ('recorded_in_request_log' if seed is not None
                                    else 'not_recorded_in_legacy_log'),
            })
            known_prompts.append(candidate['instruction'] + ' ' + candidate['input'])
            if len(accepted) >= args.count:
                break
        if len(accepted) >= args.count:
            break

    write_jsonl(output_path, accepted)
    report = {
        'raw_log': str(log_path), 'raw_requests': len(read_jsonl(log_path)),
        'accepted_rows': len(accepted), 'target_rows': args.count,
        'shortfall': max(args.count - len(accepted), 0),
        'rejection_counts': dict(counts),
        'holdout_filter': 'Training candidates were checked against core train, extra real, validation, and test prompts before acceptance.',
        'interpretation': 'Malformed non-string fields are rejected, not stringified. Empty input is accepted only as an empty string.',
    }
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps(report, indent=2, ensure_ascii=False) + '\n',
                           encoding='utf-8')
    print(json.dumps(report, indent=2, ensure_ascii=False))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--data', default='instruction_tuning/data')
    parser.add_argument('--log', default='instruction_tuning/data/synthetic_filtered_generation_log.jsonl')
    parser.add_argument('--output', default='instruction_tuning/data/synthetic_rebuilt.jsonl')
    parser.add_argument('--report', default='instruction_tuning/data/synthetic_rebuilt_report.json')
    parser.add_argument('--count', type=int, default=2000)
    parser.add_argument('--near-duplicate-threshold', type=float, default=0.93)
    parser.add_argument('--overwrite', action='store_true')
    main(parser.parse_args())
