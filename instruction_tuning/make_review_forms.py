"""Create paired, blinded comparison forms from seed-42 model outputs."""
import argparse
import csv
import json
import random
from collections import Counter
from pathlib import Path


DEFAULT_PAIRS = [
    'real500_42:synthetic250_42',
    'real500_42:synthetic500_42',
    'real500_42:synthetic1000_42',
    'real500_42:synthetic2000_42',
    'replay500_42:synthetic500_42',
    'replay2000_42:synthetic2000_42',
]


def load_csv(path):
    with Path(path).open(encoding='utf-8', newline='') as stream:
        return {row['id']: row for row in csv.DictReader(stream)}


def write_csv(path, rows):
    path = Path(path)
    with path.open('w', encoding='utf-8', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]) if rows else [
            'item_id', 'comparison_code', 'instruction', 'input', 'reference_answer',
            'candidate_A', 'candidate_B', 'preferred', 'reason'])
        writer.writeheader()
        writer.writerows(rows)


def main(args):
    source = Path(args.evaluations)
    pairs = {f'C{index}': tuple(pair.split(':', 1))
             for index, pair in enumerate(args.pairs or DEFAULT_PAIRS, 1)}
    models = {name: load_csv(source / f'{name}.csv') for pair in pairs.values() for name in pair}
    shared_ids = set.intersection(*(set(rows) for rows in models.values()))
    ids = sorted(shared_ids)
    rng = random.Random(args.seed)
    if args.limit and len(ids) > args.limit:
        ids = sorted(rng.sample(ids, args.limit))
    forms, keys = [], []
    auto_ties = Counter()
    for code, (left_name, right_name) in pairs.items():
        for item_id in ids:
            left, right = models[left_name][item_id], models[right_name][item_id]
            if ' '.join(left['response'].split()).casefold() == ' '.join(right['response'].split()).casefold():
                auto_ties[code] += 1
                continue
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
    summary = {
        'seed': args.seed, 'requested_prompts_per_comparison': len(ids),
        'n_human_review_items_total': len(forms),
        'auto_ties_by_comparison': dict(auto_ties),
        'human_review_items_by_comparison': {
            code: len(ids) - auto_ties[code] for code in pairs
        },
        'note': 'Responses identical after whitespace/case normalization are ties and are not sent to reviewers.',
    }
    (output / 'review_generation_summary.json').write_text(
        json.dumps(summary, indent=2, ensure_ascii=False) + '\n', encoding='utf-8')
    (output / 'README.txt').write_text(
        'Each reviewer independently chooses A, B, or tie based on which answer better follows the instruction and is factually/relevantly correct. '
        'Use the reference answer as a guide, not as a required exact wording. Do not open answer_key.csv until both forms are complete.\n',
        encoding='utf-8')
    print(f'Created {len(forms)} non-identical blinded comparisons per reviewer; '
          f'auto-tied {sum(auto_ties.values())} identical pairs.')


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--evaluations', default='instruction_tuning/evaluations_full_test_corrected')
    parser.add_argument('--output', default='instruction_tuning/review')
    parser.add_argument('--limit', type=int, default=50)
    parser.add_argument('--seed', type=int, default=7321)
    parser.add_argument('--pairs', nargs='*', default=None,
                        help='Optional LEFT_SYSTEM:RIGHT_SYSTEM pairs; default uses corrected seed-42 conditions.')
    main(parser.parse_args())
