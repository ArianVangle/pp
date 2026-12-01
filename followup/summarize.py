import argparse
import json
from collections import Counter
from pathlib import Path
from statistics import mean, stdev

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from sklearn.metrics import f1_score
from scipy.stats import t as student_t

from experiment import COUNTS, read_rows, write_csv


def run(work):
    metrics = read_rows(work / 'metrics.csv')
    timeline = read_rows(work / 'curves.csv')
    predictions = read_rows(work / 'predictions.csv')
    synthetic = read_rows(work / 'synthetic.csv')
    test = read_rows(work / 'test.csv')
    conditions = {0: ['baseline'], **{n: ['synthetic', 'real_replay'] for n in COUNTS if n}}
    seeds = sorted({int(row['seed']) for row in metrics})
    if len(seeds) < 5:
        raise ValueError(f'at least 5 seeds are required for the revised comparison; found {len(seeds)}')
    by_run = {}
    for row in metrics:
        key = (row['condition'], int(row['synthetic']), int(row['seed']))
        if key in by_run:
            raise ValueError(f'duplicate metric row: {key}')
        by_run[key] = row
    expected = {(c, n, seed) for n, cs in conditions.items() for c in cs for seed in seeds}
    if set(by_run) != expected:
        raise ValueError(f'missing/unexpected runs: missing={expected-set(by_run)}, extra={set(by_run)-expected}')
    if len(timeline) != len(expected) * 10:
        raise ValueError(f'expected {len(expected)*10} curve rows, found {len(timeline)}')
    if len({r['id'] for r in synthetic}) != 2000:
        raise ValueError('synthetic corpus must contain 2000 unique IDs')
    if set(Counter(r['label'] for r in synthetic).values()) != {200}:
        raise ValueError('synthetic corpus must contain 200 examples per class')

    observed = {}
    for row in predictions:
        key = (row['condition'], int(row['synthetic']), int(row['seed']))
        observed.setdefault(key, []).append(row)
    if len(predictions) != len(test) * len(expected) or set(observed) != expected:
        raise ValueError('prediction rows do not match expected runs and test size')
    for key, rows in observed.items():
        if [(r['id'], r['label']) for r in rows] != [(r['id'], r['label']) for r in test]:
            raise ValueError(f'test IDs/labels/order mismatch for {key}')
        recomputed = f1_score([r['label'] for r in rows], [r['prediction'] for r in rows], average='macro')
        original = float(by_run[key]['macro_f1'])
        if abs(recomputed - original) >= 1e-10:
            raise ValueError(f'macro-F1 mismatch for {key}: {recomputed} != {original}')

    baseline = {seed: 100 * float(by_run['baseline', 0, seed]['macro_f1']) for seed in seeds}
    def mean_ci(values):
        half_width = student_t.ppf(0.975, df=len(values)-1) * stdev(values) / (len(values) ** 0.5)
        center = mean(values)
        return center - half_width, center + half_width
    result = []
    for n, cs in conditions.items():
        for condition in cs:
            f1 = [100 * float(by_run[condition, n, seed]['macro_f1']) for seed in seeds]
            losses = [float(by_run[condition, n, seed]['validation_loss']) for seed in seeds]
            deltas = [value - baseline[seed] for value, seed in zip(f1, seeds)]
            seconds = [float(by_run[condition, n, seed]['seconds']) for seed in seeds]
            f1_low, f1_high = mean_ci(f1)
            loss_low, loss_high = mean_ci(losses)
            delta_low, delta_high = mean_ci(deltas)
            result.append(dict(
                condition=condition, added_examples=n,
                validation_loss_mean=mean(losses), validation_loss_sd=stdev(losses),
                validation_loss_ci95_low=loss_low, validation_loss_ci95_high=loss_high,
                macro_f1_mean=mean(f1), macro_f1_sd=stdev(f1),
                macro_f1_ci95_low=f1_low, macro_f1_ci95_high=f1_high,
                delta_f1_mean=mean(deltas), delta_f1_sd=stdev(deltas),
                delta_f1_ci95_low=delta_low, delta_f1_ci95_high=delta_high,
                delta_by_seed=';'.join(f'{seed}:{delta:.6f}' for seed, delta in zip(seeds, deltas)),
                head_train_seconds_mean=mean(seconds),
            ))
    write_csv(work / 'summary.csv', result)

    paired_contrasts = []
    for n in [value for value in COUNTS if value]:
        f1_diffs = [100 * (float(by_run['synthetic', n, seed]['macro_f1']) -
                           float(by_run['real_replay', n, seed]['macro_f1'])) for seed in seeds]
        loss_diffs = [float(by_run['synthetic', n, seed]['validation_loss']) -
                      float(by_run['real_replay', n, seed]['validation_loss']) for seed in seeds]
        f1_low, f1_high = mean_ci(f1_diffs)
        loss_low, loss_high = mean_ci(loss_diffs)
        paired_contrasts.append({
            'added_examples': n, 'n_seeds': len(seeds),
            'macro_f1_synthetic_minus_real_replay_mean': mean(f1_diffs),
            'macro_f1_paired_sd': stdev(f1_diffs),
            'macro_f1_paired_ci95_low': f1_low,
            'macro_f1_paired_ci95_high': f1_high,
            'validation_loss_synthetic_minus_real_replay_mean': mean(loss_diffs),
            'validation_loss_paired_sd': stdev(loss_diffs),
            'validation_loss_paired_ci95_low': loss_low,
            'validation_loss_paired_ci95_high': loss_high,
            'macro_f1_difference_by_seed': ';'.join(f'{seed}:{value:.6f}' for seed, value in zip(seeds, f1_diffs)),
            'validation_loss_difference_by_seed': ';'.join(f'{seed}:{value:.6f}' for seed, value in zip(seeds, loss_diffs)),
        })
    write_csv(work / 'paired_contrasts.csv', paired_contrasts)

    def class_f1(condition, count):
        per_seed = []
        labels = sorted({r['label'] for r in test})
        for seed in seeds:
            rows = observed[condition, count, seed]
            per_seed.append(f1_score([r['label'] for r in rows], [r['prediction'] for r in rows],
                                     labels=labels, average=None))
        return {label: mean(row[idx] for row in per_seed) for idx, label in enumerate(labels)}

    labels = sorted({r['label'] for r in test})
    class_summary, confusion_rows = [], []
    for n, cs in conditions.items():
        for condition in cs:
            per_seed_f1 = []
            per_seed_confusion = []
            for seed in seeds:
                rows = observed[condition, n, seed]
                y_true = [r['label'] for r in rows]
                y_pred = [r['prediction'] for r in rows]
                per_seed_f1.append(f1_score(y_true, y_pred, labels=labels, average=None))
                matrix = Counter(zip(y_true, y_pred))
                per_seed_confusion.append(matrix)
            support = Counter(r['label'] for r in test)
            for idx, label in enumerate(labels):
                values = [float(scores[idx]) for scores in per_seed_f1]
                class_summary.append({
                    'condition': condition, 'added_examples': n, 'label': label,
                    'test_support': support[label], 'macro_f1_mean_across_seeds': mean(values),
                    'macro_f1_sd_across_seeds': stdev(values),
                })
            for true_label in labels:
                for predicted_label in labels:
                    count = sum(matrix.get((true_label, predicted_label), 0) for matrix in per_seed_confusion)
                    confusion_rows.append({
                        'condition': condition, 'added_examples': n,
                        'true_label': true_label, 'predicted_label': predicted_label,
                        'count_across_seeds': count,
                        'rate_per_true_example_per_seed': count / (support[true_label] * len(seeds)),
                    })
    write_csv(work / 'class_summary.csv', class_summary)
    write_csv(work / 'confusion_counts.csv', confusion_rows)

    base_by_class = class_f1('baseline', 0)
    synth_by_class = class_f1('synthetic', max(n for n in COUNTS if n))
    class_changes = {label: 100 * (synth_by_class[label] - base_by_class[label]) for label in base_by_class}
    by_step = {}
    for n, cs in conditions.items():
        for condition in cs:
            run_curves = [r for r in timeline if r['condition'] == condition and int(r['synthetic']) == n]
            by_step[f'{condition}:{n}'] = [{
                'step': step,
                'val': mean(float(r['validation_loss']) for r in run_curves if int(r['step']) == step),
                'train': mean(float(r['train_loss']) for r in run_curves if int(r['step']) == step),
            } for step in range(50, 501, 50)]
    summary = dict(
        results=result,
        paired_contrasts=paired_contrasts,
        source_counts=dict(Counter(r['source'] for r in synthetic)),
        by_step=by_step,
        largest_class_f1_drops=sorted(class_changes.items(), key=lambda pair: pair[1])[:4],
        interpretation='Compare synthetic with real_replay at each added_examples value; both use the same 500-step budget and total training-set size.',
    )
    (work / 'summary.json').write_text(json.dumps(summary, indent=2), encoding='utf-8')
    print(json.dumps(summary, indent=2)[:6000])

    plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 9,
                         'axes.spines.right': False, 'axes.spines.top': False})
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.2), layout='constrained')
    colors = {'baseline': '#333333', 'synthetic': '#245773', 'real_replay': '#b36b32'}
    for ax, metric, label in [
        (axes[0], 'validation_loss', 'Validation loss'),
        (axes[1], 'macro_f1', 'Macro-F1, %'),
    ]:
        for condition in ['baseline', 'synthetic', 'real_replay']:
            rows = [r for r in result if r['condition'] == condition]
            if not rows:
                continue
            x = [int(r['added_examples']) for r in rows]
            ax.errorbar(x, [r[f'{metric}_mean'] for r in rows],
                        yerr=[r[f'{metric}_sd'] for r in rows], label=condition,
                        color=colors[condition], linewidth=1.3, marker='o', markersize=4, capsize=3)
        ax.set(xlabel='Число добавленных примеров', ylabel=label, xticks=COUNTS)
        ax.yaxis.grid(color='#d9dfe2', linewidth=.6)
        ax.set_axisbelow(True)
        ax.legend(frameon=False)
    fig.savefig(work / 'results.png', dpi=230)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--work', required=True, type=Path)
    run(parser.parse_args().work)
