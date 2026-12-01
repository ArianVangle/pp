"""Validate and recalculate the two BANKING77 protocols from archived outputs."""
import argparse
import csv
import hashlib
import json
import os
import shutil
import subprocess
import sys
import tempfile
from collections import Counter
from pathlib import Path
from statistics import mean

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
DOSES = (250, 500, 1000, 2000)
SEEDS = tuple(range(42, 52))


def read_rows(path):
    with path.open(encoding='utf-8', newline='') as file:
        return list(csv.DictReader(file))


def sha(path):
    with path.open('rb') as file:
        return hashlib.file_digest(file, 'sha256').hexdigest()


def run(script, *args):
    env = {**os.environ, 'OPENBLAS_NUM_THREADS': '1', 'PYTHONDONTWRITEBYTECODE': '1'}
    subprocess.run([sys.executable, str(script), *map(str, args)], check=True,
                   env=env, stdout=subprocess.DEVNULL)


def compare_csv(a, b):
    old = read_rows(a)
    new = read_rows(b)
    if len(old) != len(new):
        raise ValueError(f'Unexpected row count: {a.name}')
    for first, second in zip(old, new):
        if first.keys() != second.keys():
            raise ValueError(f'Unexpected CSV columns: {a.name}')
        for key, left in first.items():
            right = second[key]
            if left == right:
                continue
            try:
                equal = abs(float(left) - float(right)) < 1e-6
            except ValueError:
                equal = False
            if not equal:
                raise ValueError(f'Unexpected value in {a.name}, column {key}: {left} != {right}')


def check_manifest(root):
    file = root / 'SHA256SUMS.txt'
    if file.exists():
        for line in file.read_text(encoding='utf-8').splitlines():
            expected, relative = line.split('  ', 1)
            if sha(root / relative) != expected:
                raise ValueError(f'Checksum mismatch: {relative}')


def followup_review(root):
    baseline_dir = root / 'followup/rerun'
    replay_dir = root / 'verification/replayed'
    old_pred = read_rows(baseline_dir / 'predictions.csv')
    new_pred = read_rows(replay_dir / 'predictions.csv')
    fields = ['condition', 'synthetic', 'seed', 'id', 'label']
    assert len(old_pred) == len(new_pred) == 90 * 734
    for a, b in zip(old_pred, new_pred):
        assert all(a[field] == b[field] for field in fields)
    changed = sum(a['prediction'] != b['prediction'] for a, b in zip(old_pred, new_pred))

    def metrics(folder):
        return {(row['condition'], int(row['synthetic']), int(row['seed'])): row
                for row in read_rows(folder / 'metrics.csv')}

    old_metrics, new_metrics = metrics(baseline_dir), metrics(replay_dir)
    assert len(old_metrics) == len(new_metrics) == 90
    assert old_metrics.keys() == new_metrics.keys()
    max_f1_pp = 100 * max(abs(float(row['macro_f1']) - float(new_metrics[k]['macro_f1']))
                         for k, row in old_metrics.items())
    max_validation_loss = max(abs(float(row['validation_loss']) - float(new_metrics[k]['validation_loss']))
                              for k, row in old_metrics.items())
    for n in DOSES:
        assert all(float(new_metrics['synthetic', n, seed]['macro_f1']) <
                   float(new_metrics['real_replay', n, seed]['macro_f1']) for seed in SEEDS)
    assert (baseline_dir / 'split_ids.csv').read_bytes() == (replay_dir / 'split_ids.csv').read_bytes()

    test = read_rows(baseline_dir / 'test.csv')
    holdout_ids = {row['id'] for row in test}
    overlap = {}
    for key in ('real500', 'extras500', 'validation', 'test'):
        ids = {row['id'] for row in read_rows(root / 'main/data' / f'{key}.csv')}
        overlap[key] = len(holdout_ids & ids)

    # Shared draws for all treatments, for evaluation IDs within class and for paired seeds.
    labels = sorted({row['label'] for row in test})
    class_index = {label: i for i, label in enumerate(labels)}
    truth = np.array([class_index[row['label']] for row in test])
    grouped = {}
    for row in old_pred:
        key = (row['condition'], int(row['synthetic']), int(row['seed']))
        grouped.setdefault(key, []).append(class_index[row['prediction']])
    rng = np.random.default_rng(4287)
    draws = 10000
    eval_weight = np.zeros((draws, len(test)), dtype=np.float32)
    for i in range(len(labels)):
        idx = np.flatnonzero(truth == i)
        eval_weight[:, idx] = rng.multinomial(len(idx), np.full(len(idx), 1 / len(idx)), size=draws)
    seed_weight = rng.multinomial(len(SEEDS), np.full(len(SEEDS), 1 / len(SEEDS)), size=draws)

    def boot(condition, dose):
        pred = np.array([grouped[condition, dose, seed] for seed in SEEDS])
        one_hot = np.eye(len(labels), dtype=np.float32)[pred].transpose(1, 0, 2)
        shape = (draws, len(SEEDS), len(labels))
        predicted_counts = (eval_weight @ one_hot.reshape(len(test), -1)).reshape(shape)
        true_positive = one_hot * (pred.T == truth[:, None])[..., None]
        correct_counts = (eval_weight @ true_positive.reshape(len(test), -1)).reshape(shape)
        f1 = (2 * correct_counts / (predicted_counts + np.bincount(truth))).mean(axis=2)
        return (f1 * seed_weight).sum(axis=1) / len(SEEDS)

    bootstrap = []
    replay_contrasts = []
    for dose in DOSES:
        diff = 100 * (boot('synthetic', dose) - boot('real_replay', dose))
        low, high = np.quantile(diff, [.025, .975])
        bootstrap.append({'dose': dose, 'lo95': float(low), 'hi95': float(high)})
        replay_contrasts.append({'dose': dose, 'mean_pp': 100 * mean(
            float(new_metrics['synthetic', dose, seed]['macro_f1']) -
            float(new_metrics['real_replay', dose, seed]['macro_f1']) for seed in SEEDS)})
    annotation_completed = {}
    for reviewer in ('a', 'b'):
        rows = read_rows(root / 'followup/annotation' / f'annotation_reviewer_{reviewer}.csv')
        annotation_completed[reviewer] = sum(bool(row['reviewer_intended_label'].strip()) for row in rows)
    return {
        'main_original_runs': 21,
        'followup_original_runs': len(old_metrics),
        'followup_replayed_runs': len(new_metrics),
        'prediction_rows': len(old_pred),
        'changed_predictions': changed,
        'max_per_run_f1_difference_pp': max_f1_pp,
        'max_per_run_validation_loss_difference': max_validation_loss,
        'holdout_size': len(test),
        'holdout_support': dict(Counter(row['label'] for row in test)),
        'overlap_with_main': overlap,
        'bootstrap_repeats_with_seeds_and_cases': draws,
        'bootstrap_paired_contrasts_pp': bootstrap,
        'replay_paired_contrasts_pp': replay_contrasts,
        'human_annotation_completed': annotation_completed,
    }


def verify(root, temp, *, skip_targeted=False):
    main = root / 'main'
    followup = root / 'followup'
    tmp_main = temp / 'main'
    tmp_followup = temp / 'followup'
    tmp_main.mkdir()
    tmp_followup.mkdir()
    check_manifest(root)
    run(main / 'analyze.py', '--runs', main / 'runs', '--output', tmp_main)
    run(main / 'check_protocol.py', '--data', main / 'data', '--raw', main / 'raw',
        '--runs', main / 'runs', '--output', tmp_main / 'integrity.json')
    run(main / 'generation_audit.py', '--source', root / 'source_csv', '--raw', main / 'raw',
        '--output', tmp_main / 'generation_decisions.csv')
    for name in ('metrics.csv', 'intervals.csv', 'paired_intervals.csv', 'main_family_intervals.csv',
                 'class_f1.csv', 'confusions.csv', 'generation_decisions.csv'):
        compare_csv(main / 'analysis' / name, tmp_main / name)

    analysis = main / 'analysis'
    keys = {row['number']: row['variant'] for row in read_rows(analysis / 'audit_key.csv')}
    audit = {}
    for row in read_rows(analysis / 'audit_labels.csv'):
        group = keys.pop(row['number'])
        totals = audit.setdefault(group, {'n': 0, 'intent_yes': 0, 'natural_yes': 0})
        totals['n'] += 1
        totals['intent_yes'] += int(row['intent'])
        totals['natural_yes'] += int(row['natural'])
    assert not keys
    assert audit == json.loads((analysis / 'semantic_audit.json').read_text(encoding='utf-8'))

    for name in ('metrics.csv', 'curves.csv', 'predictions.csv', 'synthetic.csv', 'test.csv'):
        shutil.copyfile(followup / 'rerun' / name, tmp_followup / name)
    run(followup / 'summarize.py', '--work', tmp_followup)
    for name in ('summary.csv', 'paired_contrasts.csv', 'class_summary.csv', 'confusion_counts.csv'):
        compare_csv(followup / 'rerun' / name, tmp_followup / name)

    cfg = json.loads((followup / 'rerun/run_config.json').read_text(encoding='utf-8'))
    assert sha(followup / 'experiment.py') == cfg['experiment_code_sha256']
    assert sha(followup / 'rerun/synthetic.csv') == cfg['synthetic_sha256']
    for split in ('train', 'test'):
        assert sha(root / 'source_csv' / f'{split}.csv') == cfg['dataset_sha256'][split]
    result = followup_review(root)
    targeted = root / 'targeted'
    if skip_targeted:
        result['targeted_status'] = 'skipped by request'
    elif targeted.is_dir():
        tmp_targeted = temp / 'targeted'
        run(targeted / 'analyze.py', '--output', tmp_targeted)
        for name in ('summary.csv', 'paired_intervals.csv', 'by_seed.csv'):
            compare_csv(targeted / 'analysis' / name, tmp_targeted / name)
        result['targeted_runs'] = 15
        result['targeted_baseline_runs'] = 5
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, default=ROOT)
    parser.add_argument('--review-json', type=Path)
    parser.add_argument('--skip-targeted', action='store_true',
                        help='Verify the main series and pilot without the optional targeted archive')
    args = parser.parse_args()
    with tempfile.TemporaryDirectory(prefix='banking77-check-') as directory:
        result = verify(args.root.resolve(), Path(directory), skip_targeted=args.skip_targeted)
    if args.review_json:
        args.review_json.write_text(json.dumps(result, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    print(json.dumps(result, ensure_ascii=False, indent=2))
