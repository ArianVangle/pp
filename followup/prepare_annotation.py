"""Create a blinded, stratified manual-review packet for the synthetic corpus."""
import argparse
import csv
import random
from collections import defaultdict
from pathlib import Path
from experiment import DESCRIPTIONS


def read_rows(path):
    with path.open(encoding='utf-8', newline='') as stream:
        return list(csv.DictReader(stream))


def write_rows(path, rows):
    with path.open('w', encoding='utf-8', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--synthetic', type=Path, required=True)
    parser.add_argument('--output-dir', type=Path, required=True)
    parser.add_argument('--templates-per-class', type=int, default=10)
    parser.add_argument('--seed', type=int, default=420)
    args = parser.parse_args()
    rows = read_rows(args.synthetic)
    by_label_source = defaultdict(list)
    for row in rows:
        by_label_source[row['label'], row['source']].append(row)

    selected = [row for row in rows if row['source'] == 'qwen']  # review all accepted model generations
    labels = sorted({row['label'] for row in rows})
    for label in labels:
        pool = by_label_source[label, 'template'][:]
        rng = random.Random(args.seed + labels.index(label))
        rng.shuffle(pool)
        if len(pool) < args.templates_per_class:
            raise ValueError(f'not enough templates for {label}')
        selected.extend(pool[:args.templates_per_class])

    rng = random.Random(args.seed)
    rng.shuffle(selected)
    packet, key = [], []
    for i, row in enumerate(selected, 1):
        item_id = f'review-{i:03d}'
        packet.append({
            'item_id': item_id, 'text': row['text'],
            'reviewer_intended_label': '', 'is_unambiguous': '',
            'naturalness_1_to_5': '', 'notes': '',
        })
        key.append({'item_id': item_id, 'source_id': row['id'],
                    'intended_label': row['label'], 'source': row['source']})
    args.output_dir.mkdir(parents=True, exist_ok=True)
    write_rows(args.output_dir / 'annotation_reviewer_a.csv', packet)
    write_rows(args.output_dir / 'annotation_reviewer_b.csv', packet)
    write_rows(args.output_dir / 'annotation_key.csv', key)
    write_rows(args.output_dir / 'annotation_label_guide.csv',
               [{'label': label, 'intent_description': description} for label, description in DESCRIPTIONS.items()])
    print(f'Wrote {len(packet)} blinded examples: {sum(r["source"] == "qwen" for r in key)} Qwen, '
          f'{sum(r["source"] == "template" for r in key)} template.')


if __name__ == '__main__':
    main()
