"""Prepare paired augmentation conditions from fixed human and synthetic sets."""
import argparse
import json
import random
from pathlib import Path

from common import normalize, read_jsonl, sha256_jsonl, write_jsonl

DOSES = (250, 500, 1000, 2000)


def main(args):
    data = Path(args.data)
    output = Path(args.output)
    real = read_jsonl(data / 'train.jsonl')
    extra = read_jsonl(data / 'extra_real.jsonl')
    synthetic = read_jsonl(args.synthetic)
    validation = read_jsonl(data / 'validation.jsonl')
    test = read_jsonl(data / 'test.jsonl')
    if len(real) != 500 or len(extra) != 500:
        raise ValueError('Expected exactly 500 core and 500 distinct extra human examples.')
    if len({r['id'] for r in real + extra}) != 1000:
        raise ValueError('Human training records must have distinct IDs.')
    if len({(r['instruction'], r.get('input', '')) for r in real + extra}) != 1000:
        raise ValueError('Human training prompts must be distinct.')
    for row in real + extra + synthetic:
        for field in ('instruction', 'input', 'output'):
            if not isinstance(row.get(field), str):
                raise ValueError(f"Training row {row.get('id')} has non-string field {field}.")
    holdout = {normalize(row['instruction'] + ' ' + row.get('input', ''))
               for row in validation + test}
    if len(synthetic) < max(DOSES):
        raise ValueError(f'Generate at least {max(DOSES)} synthetic instruction-response records first.')
    for row in real + extra + synthetic[:max(DOSES)]:
        key = normalize(row['instruction'] + ' ' + row.get('input', ''))
        if key in holdout:
            raise ValueError(f"Training prompt {row.get('id')} overlaps validation or test data.")
    output.mkdir(parents=True, exist_ok=True)
    conditions = {'real500': real, 'real1000': real + extra}
    synthetic = synthetic[:max(DOSES)]
    for dose in DOSES:
        added = synthetic[:dose]
        conditions[f'synthetic{dose}'] = real + added
        rng = random.Random(42000 + dose)
        replay = []
        for index in range(dose):
            source = dict(real[rng.randrange(len(real))])
            source['id'] = f'replay-{dose}-{index:04d}'
            source['source'] = 'real_replay'
            replay.append(source)
        conditions[f'replay{dose}'] = real + replay
    rows = []
    for name, records in conditions.items():
        write_jsonl(output / f'{name}.jsonl', records)
        rows.append({'condition': name, 'n_total': len(records), 'n_human_unique': len(real) if name != 'real1000' else 1000,
                     'n_synthetic': int(name.replace('synthetic', '')) if name.startswith('synthetic') else 0,
                     'n_replay': int(name.replace('replay', '')) if name.startswith('replay') else 0,
                     'file': f'{name}.jsonl'})
    (output / 'conditions.json').write_text(json.dumps(rows, indent=2) + '\n', encoding='utf-8')
    integrity = {
        'synthetic_source': str(Path(args.synthetic)),
        'synthetic_source_sha256': sha256_jsonl(args.synthetic),
        'core_train_rows': len(real), 'extra_real_rows': len(extra),
        'validation_rows': len(validation), 'test_rows': len(test),
        'accepted_synthetic_rows_used': max(DOSES),
        'non_string_training_fields': 0,
        'normalized_prompt_overlap_with_validation_or_test': 0,
        'condition_rows': {row['condition']: row['n_total'] for row in rows},
        'checks': [
            'Every instruction, input, and output is a string.',
            'No final training prompt exactly overlaps validation or test after normalization.',
        ],
    }
    (output / 'integrity_report.json').write_text(
        json.dumps(integrity, indent=2, ensure_ascii=False) + '\n', encoding='utf-8')
    print(json.dumps([{r['condition']: r['n_total']} for r in rows], ensure_ascii=False))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--data', default='instruction_tuning/data')
    parser.add_argument('--synthetic', default='instruction_tuning/data/synthetic_filtered.jsonl')
    parser.add_argument('--output', default='instruction_tuning/conditions_corrected')
    main(parser.parse_args())
