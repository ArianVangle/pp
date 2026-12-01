"""Descriptive lexical diagnostics; these are not a substitute for human review."""
import argparse
import csv
import random
import re
from collections import Counter, defaultdict
from pathlib import Path
from statistics import mean


def words(text):
    return re.findall(r"[a-z]+(?:'[a-z]+)?|[£€]?\d+(?:[.,]\d+)?", text.casefold())


def jaccard(a, b):
    union = a | b
    return len(a & b) / len(union) if union else 0.0


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--synthetic', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--pairs-per-group', type=int, default=10000)
    parser.add_argument('--seed', type=int, default=42)
    args = parser.parse_args()
    with args.synthetic.open(encoding='utf-8', newline='') as stream:
        rows = list(csv.DictReader(stream))
    groups = defaultdict(list)
    for row in rows:
        groups[row['source']].append(row)
    output = []
    for source, group in sorted(groups.items()):
        token_lists = [words(row['text']) for row in group]
        vocabulary = {token for ts in token_lists for token in ts}
        token_count = sum(map(len, token_lists))
        rng = random.Random(args.seed + len(source))
        sets = [set(ts) for ts in token_lists]
        scores = []
        if len(sets) > 1:
            for _ in range(args.pairs_per_group):
                i, j = rng.sample(range(len(sets)), 2)
                scores.append(jaccard(sets[i], sets[j]))
        class_counts = Counter(row['label'] for row in group)
        output.append({
            'source': source,
            'n_examples': len(group),
            'n_classes': len(class_counts),
            'min_per_class': min(class_counts.values()),
            'max_per_class': max(class_counts.values()),
            'mean_words_per_example': f'{mean(map(len, token_lists)):.4f}',
            'pooled_type_token_ratio': f'{len(vocabulary)/token_count:.6f}',
            'sampled_pairwise_token_jaccard': f'{mean(scores):.6f}' if scores else '',
            'unique_normalized_texts': len({' '.join(row['text'].casefold().split()) for row in group}),
        })
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open('w', encoding='utf-8', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(output[0]))
        writer.writeheader()
        writer.writerows(output)
    for row in output:
        print(row)
    print('Lexical overlap is descriptive only; it cannot establish intent correctness.')


if __name__ == '__main__':
    main()
