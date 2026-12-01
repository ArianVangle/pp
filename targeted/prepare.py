"""Freeze the pair, the evaluation splits and the baseline controls."""
import argparse
import json
import random
import sys
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'main'))
from data_protocol import normalize, read_rows, write_rows

HERE = Path(__file__).resolve().parent

def main():
    (HERE / 'data').mkdir(exist_ok=True)
    main_data = ROOT / 'main/data'
    real_pool = read_rows(main_data / 'real500.csv')
    real_source = read_rows(ROOT / 'source_csv/train.csv')
    real_test = read_rows(ROOT / 'source_csv/test.csv')
    prior = [main_data / f'{s}.csv' for s in ('real500', 'extras500', 'validation', 'test')]
    prior += [ROOT / 'followup/rerun' / f'{s}.csv' for s in ('train', 'validation', 'test')]
    watched = {normalize(r['text']) for path in prior for r in read_rows(path)}
    canonical = Counter(normalize(r['text']) for r in [*real_source, *real_test])
    fresh = defaultdict(list)
    for i, row in enumerate(real_source):
        label = row['category']
        key = normalize(row['text'])
        if key not in watched and canonical[key] == 1:
            fresh[label].append(dict(id=f'train-{i}', text=row['text'].strip(), label=label))

    mistakes = Counter()
    unique = defaultdict(set)
    for seed in (42, 43, 44):
        val = read_rows(ROOT / 'main/runs' / f'baseline_{seed}' / 'validation_predictions.csv')
        labels = {r['target']: r['label'] for r in val}
        for row in val:
            true, pred = row['label'], labels[row['prediction']]
            if true != pred:
                k = tuple(sorted((true, pred)))
                mistakes[k] += 1
                unique[k].add(row['id'])
    # Outcome-blind tie break by coverage for an additional unseen evaluation.
    order = sorted(mistakes, key=lambda k: (-mistakes[k], -len(unique[k]),
                                           -min(len(fresh[label]) for label in k), k))
    pair = order[0]
    protocol = dict(
        pair=list(pair), pair_selection='Validation mutual mistakes, distinct validation IDs, unused split coverage, lexical order',
        pair_selection_rows=[dict(pair=list(k), mutual_errors=mistakes[k], unique_errors=len(unique[k]),
                                  unused_support=[len(fresh[l]) for l in k]) for k in order],
        seeds=[42,43,44,45,46], baseline_steps=125, extension_steps=25, batch_size=20,
        shared_real_per_extension_step=10, added_per_extension_step=10, added_examples=250,
        primary_metric='Mean F1 over both chosen classes on the 400-example already inspected official test, exploratory',
        secondary_metrics=['Mutual confusion rate', '10-class macro-F1', 'Validation loss', 'Mean F1 on fresh pair-only subset'],
        success='Targeted vs ordinary and replay: lower 95% confidence bound above zero for both primary contrasts; report overall macro-F1 separately',
        bootstrap='10000 paired stratified example resamples; fixed seeds for primary intervals',
    )
    (HERE / 'protocol.json').write_text(json.dumps(protocol,indent=2)+'\n', encoding='utf-8')
    fresh_set = [r for label in pair for r in fresh[label]]
    if fresh_set and min(len(fresh[label]) for label in pair)>0:
        write_rows(HERE / 'data/fresh.csv',fresh_set)
    ordinary=[row for row in read_rows(main_data / 'synth2000.csv') if row['label'] in pair]
    standard=[]
    replay=[]
    for label in pair:
        selected=[r for r in ordinary if r['label']==label][:125]
        assert len(selected)==125
        standard.extend(selected)
        real=[r for r in real_pool if r['label']==label]
        for r in random.Random(508 + sorted({r['label'] for r in real_pool}).index(label)).choices(real,k=125):
            replay.append(r)
    write_rows(HERE / 'data/ordinary.csv',standard)
    write_rows(HERE / 'data/replay.csv',replay)
    print(json.dumps(protocol,indent=2))

if __name__ == '__main__':
    main()
