"""Attach request-level provenance from raw generation logs to filtered records."""
import argparse
import json
from pathlib import Path

from common import GENERATOR_MODEL, GENERATOR_REVISION, normalize, read_jsonl, write_jsonl
from generate_synthetic import parse_array


def index_generation_records(log, log_name):
    by_example = {}
    for record in log:
        for item in parse_array(str(record.get('raw_output', ''))):
            if not isinstance(item, dict):
                continue
            if any(not isinstance(item.get(key), str) for key in ('instruction', 'input', 'output')):
                continue
            instruction = item['instruction'].strip()
            context = item['input'].strip()
            answer = item['output'].strip()
            prompt_key = normalize(instruction + ' ' + context)
            answer_key = normalize(answer)
            if prompt_key and answer_key:
                by_example.setdefault((prompt_key, answer_key), []).append({
                    'generation_request': int(record.get('request', 0)),
                    'generation_seed': record.get('seed'),
                    'generator_model': GENERATOR_MODEL,
                    'generator_revision': GENERATOR_REVISION,
                    'generation_log': log_name,
                })
    return by_example


def main(args):
    rows = read_jsonl(args.data)
    log = read_jsonl(args.log)
    by_example = index_generation_records(log, Path(args.log).name)
    matched = unknown = 0
    for row in rows:
        if row.get('source') != 'synthetic':
            continue
        if not all(isinstance(row.get(key), str) for key in ('instruction', 'input', 'output')):
            row.update({'generation_request': None, 'generation_seed': None,
                        'seed_provenance': 'source_fields_not_strings'})
            unknown += 1
            continue
        key = (normalize(row['instruction'] + ' ' + row.get('input', '')),
               normalize(row['output']))
        matches = by_example.get(key, [])
        if len(matches) == 1:
            lineage = matches[0]
            row.update(lineage)
            row['seed_provenance'] = 'recorded_in_request_log' if lineage['generation_seed'] is not None else 'not_recorded_in_legacy_log'
            matched += 1
        elif len(matches) > 1:
            row.update({
                'generation_request': None, 'generation_seed': None,
                'generation_request_candidates': [match['generation_request'] for match in matches],
                'generator_model': GENERATOR_MODEL, 'generator_revision': GENERATOR_REVISION,
                'seed_provenance': 'ambiguous_exact_example_match',
            })
            unknown += 1
        else:
            row.update({
                'generation_request': None, 'generation_seed': None,
                'generator_model': GENERATOR_MODEL, 'generator_revision': GENERATOR_REVISION,
                'seed_provenance': 'request_not_found_in_log',
            })
            unknown += 1
    write_jsonl(args.data, rows)
    report = {
        'dataset': args.data, 'request_log': args.log,
        'synthetic_rows': matched + unknown,
        'matched_to_request_log': matched,
        'missing_request_record': unknown,
        'seed_metadata_missing': sum(row.get('seed_provenance') == 'not_recorded_in_legacy_log' for row in rows),
        'note': 'Legacy generation logs did not record per-request seeds; these remain null rather than inferred.',
    }
    Path(args.report).write_text(json.dumps(report, indent=2, ensure_ascii=False) + '\n',
                                 encoding='utf-8')
    print(json.dumps(report, indent=2, ensure_ascii=False))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--data', default='instruction_tuning/data/synthetic_filtered.jsonl')
    parser.add_argument('--log', default='instruction_tuning/data/synthetic_filtered_generation_log.jsonl')
    parser.add_argument('--report', default='instruction_tuning/data/synthetic_lineage_report.json')
    main(parser.parse_args())
