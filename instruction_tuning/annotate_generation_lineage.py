"""Attach request-level provenance from raw generation logs to filtered records."""
import argparse
import json
from pathlib import Path

from common import GENERATOR_MODEL, GENERATOR_REVISION, normalize, read_jsonl, write_jsonl
from generate_synthetic import parse_array


def main(args):
    rows = read_jsonl(args.data)
    log = read_jsonl(args.log)
    by_prompt = {}
    for record in log:
        for item in parse_array(str(record.get('raw_output', ''))):
            if not isinstance(item, dict):
                continue
            instruction = str(item.get('instruction', '')).strip()
            context = str(item.get('input', '')).strip()
            answer = str(item.get('output', '')).strip()
            key = normalize(instruction + ' ' + context)
            if key and answer:
                by_prompt.setdefault(key, {
                    'generation_request': int(record.get('request', 0)),
                    'generation_seed': record.get('seed'),
                    'generator_model': GENERATOR_MODEL,
                    'generator_revision': GENERATOR_REVISION,
                })
    matched = unknown = 0
    for row in rows:
        if row.get('source') != 'synthetic':
            continue
        lineage = by_prompt.get(normalize(row['instruction'] + ' ' + row.get('input', '')))
        if lineage:
            row.update(lineage)
            row['seed_provenance'] = 'recorded_in_request_log' if lineage['generation_seed'] is not None else 'not_recorded_in_legacy_log'
            matched += 1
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
