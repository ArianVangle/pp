"""Compute lightweight lexical metrics for held-out generation CSVs."""
import argparse
import csv
import json
import random
import re
from collections import Counter
from pathlib import Path


def tokens(text):
    return re.findall(r"\w+", text.casefold(), flags=re.UNICODE)


def rouge_l_f1(reference, response):
    ref, hyp = tokens(reference), tokens(response)
    if not ref or not hyp:
        return 0.0
    previous = [0] * (len(hyp) + 1)
    for token in ref:
        current = [0]
        for j, candidate in enumerate(hyp, 1):
            current.append(previous[j - 1] + 1 if token == candidate
                           else max(previous[j], current[j - 1]))
        previous = current
    lcs = previous[-1]
    precision, recall = lcs / len(hyp), lcs / len(ref)
    return 2 * precision * recall / (precision + recall) if precision + recall else 0.0


def unigram_f1(reference, response):
    ref, hyp = Counter(tokens(reference)), Counter(tokens(response))
    overlap = sum((ref & hyp).values())
    if not ref or not hyp or not overlap:
        return 0.0
    precision, recall = overlap / sum(hyp.values()), overlap / sum(ref.values())
    return 2 * precision * recall / (precision + recall)


def load_scores(path):
    with Path(path).open(encoding="utf-8", newline="") as stream:
        rows = list(csv.DictReader(stream))
    return {
        row["id"]: {
            "rouge_l_f1": rouge_l_f1(row["reference"], row["response"]),
            "unigram_f1": unigram_f1(row["reference"], row["response"]),
            "response_tokens": len(tokens(row["response"])),
        }
        for row in rows
    }


def bootstrap_mean_ci(values, seed=7321, iterations=10000):
    rng = random.Random(seed)
    n = len(values)
    means = sorted(sum(values[rng.randrange(n)] for _ in range(n)) / n
                   for _ in range(iterations))
    return [means[int(0.025 * iterations)], means[int(0.975 * iterations)]]


def main(args):
    systems = {name: load_scores(Path(args.evaluations) / f"{name}.csv")
               for name in args.systems}
    ids = set.intersection(*(set(scores) for scores in systems.values()))
    if any(set(scores) != ids for scores in systems.values()):
        raise ValueError("All systems must contain the same held-out IDs.")
    metrics = ("rouge_l_f1", "unigram_f1", "response_tokens")
    summary = {
        "n_examples": len(ids),
        "systems": {
            name: {metric: sum(scores[i][metric] for i in ids) / len(ids)
                   for metric in metrics}
            for name, scores in systems.items()
        },
        "paired_differences": {},
        "method": "Whitespace-independent Unicode word tokens; ROUGE-L F1 and unigram F1 against the single reference answer. Paired bootstrap 95% percentile intervals over held-out IDs; descriptive only.",
    }
    for comparison in args.compare:
        left, right = comparison.split(":", 1)
        key = f"{left}_minus_{right}"
        summary["paired_differences"][key] = {}
        for metric in metrics:
            differences = [systems[left][i][metric] - systems[right][i][metric]
                           for i in sorted(ids)]
            summary["paired_differences"][key][metric] = {
                "mean": sum(differences) / len(differences),
                "bootstrap_95_ci": bootstrap_mean_ci(differences),
            }
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n",
                      encoding="utf-8")
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--evaluations", default="instruction_tuning/evaluations_full_test")
    parser.add_argument("--output", default="instruction_tuning/automatic_metrics.json")
    parser.add_argument("--systems", nargs="+", default=[
        "base", "real500_42", "synthetic500_42", "replay500_42", "real1000_42",
    ])
    parser.add_argument("--compare", nargs="+", default=[
        "synthetic500_42:replay500_42",
        "synthetic500_42:real1000_42",
        "synthetic500_42:real500_42",
    ])
    main(parser.parse_args())
