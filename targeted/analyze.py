"""Recalculate the paired augmentation experiment from its archived predictions."""
import argparse
import csv
import json
import sys
from collections import Counter
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent/'main'))
from data_protocol import normalize, read_rows, write_rows
from analyze import weights

ARMS = ('baseline','replay','ordinary','targeted')
COMPARISONS = (('targeted','replay'),('targeted','ordinary'),('targeted','baseline'),
               ('ordinary','replay'),('replay','baseline'),('ordinary','baseline'))
DISPLAY = {
    'baseline':'500 реальных',
    'replay':'Повтор реальных',
    'ordinary':'Обычная синтетика',
    'targeted':'Целевая синтетика',
}

def calculate(draws, truth, predicted, losses, pair_ids, labels, metrics):
    class_hot = np.eye(labels,dtype=np.float32)[predicted]
    correct_hot = class_hot * (predicted==truth[None,:])[...,None]
    shape = len(truth), -1
    real = (draws @ np.eye(labels,dtype=np.float32)[truth])[:,None,:]
    pred = (draws @ class_hot.transpose(1,0,2).reshape(shape)).reshape(len(draws),-1,labels)
    correct = (draws @ correct_hot.transpose(1,0,2).reshape(shape)).reshape(len(draws),-1,labels)
    divisor = real+pred
    f1 = np.divide(2*correct,divisor,out=np.zeros_like(correct),where=divisor>0)
    pair_rows = np.isin(truth,pair_ids)
    paired_mistakes = pair_rows[None,:] & (predicted!=truth[None,:]) & np.isin(predicted,pair_ids)
    result = {
        'pair_f1':f1[:,:,pair_ids].mean(axis=2),
        'macro_f1':f1.mean(axis=2),
        'mutual_error':(draws @ paired_mistakes.T)/np.sum(draws[:,pair_rows],axis=1,keepdims=True),
        'loss': (draws @ losses.T)/draws.sum(axis=1,keepdims=True),
        'class_1_f1':f1[:,:,pair_ids[0]],
        'class_2_f1':f1[:,:,pair_ids[1]],
    }
    return {name:result[name] for name in metrics}

def verify_exposures(results, seeds, pair):
    core = {r['id']:r['label'] for r in read_rows(HERE.parent/'main/data/real500.csv')}
    targets = {key:read_rows(HERE/'data'/f'{key}.csv') for key in ('ordinary','replay','targeted')}
    for key, rows in targets.items():
        assert Counter(r['label'] for r in rows)==dict.fromkeys(pair,125), key
    real = {normalize(r['text']) for split in ('train','test') for r in read_rows(HERE.parent/'source_csv'/f'{split}.csv')}
    for condition in ('ordinary','targeted'):
        texts = [normalize(r['text']) for r in targets[condition]]
        assert len(set(texts))==250 and set(texts).isdisjoint(real)
    previous = [HERE.parent/'main/data'/f'{name}.csv' for name in ('real500','extras500','validation','test')]
    previous += [HERE.parent/'followup/rerun'/f'{name}.csv' for name in ('train','validation','test')]
    past = {normalize(row['text']) for path in previous for row in read_rows(path)}
    fresh = read_rows(HERE/'data/fresh.csv')
    assert {normalize(r['text']) for r in fresh}.isdisjoint(past)
    assert Counter(r['label'] for r in fresh)==dict(zip(pair,(9,33)))
    candidates = {r['id']:r for r in read_rows(HERE/'qwen/candidates.csv')}
    raw = {entry['request']:entry for entry in (
        json.loads(line) for line in (HERE/'qwen/generation.jsonl').read_text().splitlines())}
    for r in targets['targeted']:
        source = candidates[r['id']]
        item = raw[source['request']]
        assert r['label']==source['label']==item['label'] and r['text']==source['text'] and r['text'] in item['raw']
    for seed in seeds:
        same = []
        for arm in ARMS[1:]:
            bucket = read_rows(results/f'{arm}_{seed}_exposure.csv')
            assert len(bucket)==500
            assert Counter(int(r['step']) for r in bucket)==dict.fromkeys(range(126,151),20)
            for step in range(126,151):
                records = [r for r in bucket if int(r['step'])==step]
                assert [int(r['position']) for r in records]==list(range(1,21))
                assert all(r['role']==('shared' if i<10 else 'added') for i,r in enumerate(records))
                assert Counter(r['label'] for r in records[10:])==dict.fromkeys(pair,5)
            shared = [(r['id'],r['label']) for r in bucket if r['role']=='shared']
            assert len(shared)==len(set(shared))==250 and all(core[key]==value for key,value in shared)
            same.append(shared)
            assert Counter((r['id'],r['label']) for r in bucket if r['role']=='added')==Counter(
                (r['id'],r['label']) for r in targets[arm])
        assert same[0]==same[1]==same[2]

def main(args):
    seeds = (42,43,44,45,46)
    pair = json.loads((HERE/'protocol.json').read_text())['pair']
    ordered_labels = sorted({r['label'] for r in read_rows(HERE.parent/'main/data/real500.csv')})
    pair_ids = [ordered_labels.index(label) for label in pair]
    verify_exposures(args.runs,seeds,pair)
    rng = np.random.default_rng(519620)
    metric_sets = {
        'test':('pair_f1','macro_f1','mutual_error','class_1_f1','class_2_f1'),
        'fresh':('pair_f1','mutual_error','class_1_f1','class_2_f1'),
        'validation':('loss',),
    }
    summary = []
    contrasts = []
    by_seed = []
    supports = {}
    for split, metrics in metric_sets.items():
        ref = read_rows(args.runs/f'baseline_42_{split}.csv')
        truth = np.array([int(r['target']) for r in ref])
        if split=='fresh':
            test = read_rows(HERE/'data/fresh.csv')
        else:
            test = read_rows(HERE.parent/'main/data'/f'{split}.csv')
        ids = [(r['id'],r['label']) for r in test]
        assert [(r['id'],r['label']) for r in ref]==ids
        stratified = weights(truth,10000,rng)
        observed = np.ones((1,len(truth)),dtype=np.float32)
        splits = np.concatenate((observed,stratified),axis=0)
        result = {}
        supports[split]={k:sum(r['label']==k for r in ref) for k in ordered_labels}
        for arm in ARMS:
            rows = [read_rows(args.runs/f'{arm}_{seed}_{split}.csv') for seed in seeds]
            assert all([(r['id'],r['label']) for r in items]==ids for items in rows)
            assert all([int(r['target']) for r in items]==list(truth) for items in rows)
            preds = np.array([[int(r['prediction']) for r in items] for items in rows])
            assert np.all((preds>=0)&(preds<len(ordered_labels)))
            loss_values = np.array([[float(r['loss']) for r in items] for items in rows],dtype=np.float32)
            result[arm] = calculate(splits,truth,preds,loss_values,pair_ids,len(ordered_labels),metrics)
            for metric, values in result[arm].items():
                factor = 1 if metric=='loss' else 100
                samples = factor * values[1:].mean(axis=1)
                scores = factor * values[0]
                low, high = np.quantile(samples,[.025,.975])
                summary.append(dict(split=split,arm=arm,metric=metric,mean=float(scores.mean()),
                                    sd=float(scores.std(ddof=1)),lo95=float(low),hi95=float(high)))
                for seed, value in zip(seeds,scores):
                    by_seed.append(dict(split=split,arm=arm,metric=metric,seed=seed,value=float(value)))
        for left,right in COMPARISONS:
            for metric in metrics:
                factor = 1 if metric=='loss' else 100
                d = factor*(result[left][metric]-result[right][metric])
                low, high = np.quantile(d[1:].mean(axis=1),[.025,.975])
                contrasts.append(dict(split=split,left=left,right=right,metric=metric,
                                      diff=float(d[0].mean()),sd=float(d[0].std(ddof=1)),
                                      lo95=float(low),hi95=float(high)))
    args.output.mkdir(parents=True,exist_ok=True)
    write_rows(args.output/'summary.csv',summary)
    write_rows(args.output/'paired_intervals.csv',contrasts)
    write_rows(args.output/'by_seed.csv',by_seed)
    output = dict(pair=pair,support=supports,summary=summary,contrasts=contrasts)
    (args.output/'summary.json').write_text(json.dumps(output,indent=2)+'\n')
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':9})
    fig, axes=plt.subplots(1,2,figsize=(8.9,2.45),layout='constrained')
    for ax, metric in zip(axes,('pair_f1','macro_f1')):
        rows=[row for row in summary if row['split']=='test' and row['metric']==metric]
        means=np.array([row['mean'] for row in rows])
        levels=list(range(len(rows)))
        lower=np.array([row['lo95'] for row in rows])
        upper=np.array([row['hi95'] for row in rows])
        # Draw bounds as segments because a percentile CI need not contain the point estimate.
        ax.hlines(levels,lower,upper,color='#2a6085',linewidth=1.3)
        ax.scatter(means,levels,color='#2a6085',s=18,zorder=2)
        ax.set_yticks(levels,[DISPLAY[row['arm']] for row in rows])
        ax.invert_yaxis()
        ax.set_xlabel('Средний F1 двух классов, %' if metric=='pair_f1' else 'Macro-F1, %')
        ax.grid(axis='x',color='#d4dbe0')
        ax.spines[['top','right']].set_visible(False)
    fig.savefig(args.output/'effect.png',dpi=210)

if __name__ == '__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--runs',type=Path,default=HERE/'results')
    parser.add_argument('--output',type=Path,default=HERE/'analysis')
    main(parser.parse_args())
