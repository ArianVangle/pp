"""Create paired, blinded comparison forms from seed-42 model outputs."""
import argparse
import csv
import json
import random
from pathlib import Path


PAIRS = {
    'C1': ('real500_42', 'synthetic500_42'),
    'C2': ('replay500_42', 'synthetic500_42'),
    'C3': ('real500_42', 'real1000_42'),
}


def load_csv(path):
    with Path(path).open(encoding='utf-8', newline='') as stream:
        return {row['id']: row for row in csv.DictReader(stream)}


def write_csv(path, rows):
    path = Path(path)
    with path.open('w', encoding='utf-8', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main(args):
    source = Path(args.evaluations)
    models = {name: load_csv(source / f'{name}.csv') for pair in PAIRS.values() for name in pair}
    shared_ids = set.intersection(*(set(rows) for rows in models.values()))
    ids = sorted(shared_ids)
    rng = random.Random(args.seed)
    if args.limit and len(ids) > args.limit:
        ids = sorted(rng.sample(ids, args.limit))
    forms, keys = [], []
    for code, (left_name, right_name) in PAIRS.items():
        for item_id in ids:
            left, right = models[left_name][item_id], models[right_name][item_id]
            if rng.random() < 0.5:
                a, b = left['response'], right['response']
                variant_a, variant_b = left_name, right_name
            else:
                a, b = right['response'], left['response']
                variant_a, variant_b = right_name, left_name
            entry_id = f'{code}-{item_id}'
            forms.append({
                'item_id': entry_id, 'comparison_code': code,
                'instruction': left['instruction'], 'input': left['input'],
                'reference_answer': left['reference'], 'candidate_A': a, 'candidate_B': b,
                'preferred': '', 'reason': '',
            })
            keys.append({'item_id': entry_id, 'comparison_code': code,
                         'variant_A': variant_a, 'variant_B': variant_b})
    rng.shuffle(forms)
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    write_csv(output / 'reviewer_a.csv', forms)
    write_csv(output / 'reviewer_b.csv', forms)
    write_csv(output / 'answer_key.csv', keys)
    (output / 'README.txt').write_text(
        'Each reviewer independently chooses A, B, or tie based on which answer better follows the instruction and is factually/relevantly correct. '
        'Use the reference answer as a guide, not as a required exact wording. Do not open answer_key.csv until both forms are complete.\n',
        encoding='utf-8')
    print(f'Created {len(forms)} blinded comparisons per reviewer.')


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--evaluations', default='instruction_tuning/evaluations')
    parser.add_argument('--output', default='instruction_tuning/review')
    parser.add_argument('--limit', type=int, default=50)
    parser.add_argument('--seed', type=int, default=7321)
    main(parser.parse_args())
