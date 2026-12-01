"""Summarize two independently completed blind annotation forms."""
import argparse
import csv
from collections import Counter, defaultdict
from pathlib import Path


def read_rows(path):
    with path.open(encoding='utf-8', newline='') as stream:
        return list(csv.DictReader(stream))


def proportion(count, total):
    return count / total if total else float('nan')


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--reviewer-a', type=Path, required=True)
    parser.add_argument('--reviewer-b', type=Path, required=True)
    parser.add_argument('--key', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    forms = [read_rows(args.reviewer_a), read_rows(args.reviewer_b)]
    key_rows = read_rows(args.key)
    key = {r['item_id']: r for r in key_rows}
    if len(key) != len(key_rows):
        raise ValueError('duplicate item_id in answer key')
    indexed = []
    for reviewer, rows in zip(['A', 'B'], forms):
        by_id = {r['item_id']: r for r in rows}
        if len(by_id) != len(rows) or set(by_id) != set(key):
            raise ValueError(f'reviewer {reviewer}: item IDs do not match the key')
        for item_id, row in by_id.items():
            label = row['reviewer_intended_label'].strip()
            ambiguity = row['is_unambiguous'].strip().casefold()
            if not label or ambiguity not in {'yes', 'no', 'true', 'false', 'да', 'нет'}:
                raise ValueError(f'reviewer {reviewer}: incomplete/invalid annotation for {item_id}')
            indexed.append((reviewer, item_id, label, ambiguity in {'yes', 'true', 'да'}))

    labels_by_item = defaultdict(dict)
    rows_by_source = defaultdict(list)
    for reviewer, item_id, label, unambiguous in indexed:
        labels_by_item[item_id][reviewer] = label
        source = key[item_id]['source']
        correct = label == key[item_id]['intended_label']
        rows_by_source[source].append((reviewer, correct, unambiguous))

    out = ['source,n,reviewer_a_accuracy,reviewer_b_accuracy,mean_accuracy,mean_unambiguous_rate']
    for source in sorted(rows_by_source):
        group = rows_by_source[source]
        n = sum(1 for item_id, row in key.items() if row['source'] == source)
        acc_a = sum(correct for reviewer, correct, _ in group if reviewer == 'A') / n
        acc_b = sum(correct for reviewer, correct, _ in group if reviewer == 'B') / n
        unambiguous = sum(value for _, _, value in group) / (2 * n)
        out.append(f'{source},{n},{acc_a:.6f},{acc_b:.6f},{(acc_a+acc_b)/2:.6f},{unambiguous:.6f}')

    a = [labels_by_item[item]['A'] for item in key]
    b = [labels_by_item[item]['B'] for item in key]
    observed = sum(x == y for x, y in zip(a, b)) / len(a)
    counts_a, counts_b = Counter(a), Counter(b)
    categories = set(counts_a) | set(counts_b)
    expected = sum(counts_a[c] * counts_b[c] for c in categories) / (len(a) ** 2)
    kappa = (observed - expected) / (1 - expected) if expected < 1 else float('nan')
    out.extend(['', f'overall_n,{len(key)}', f'interrater_exact_agreement,{observed:.6f}', f'cohen_kappa,{kappa:.6f}'])
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text('\n'.join(out) + '\n', encoding='utf-8')
    print('\n'.join(out))


if __name__ == '__main__':
    main()
