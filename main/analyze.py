import argparse
import json
from collections import defaultdict
from pathlib import Path
from statistics import mean, stdev

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

from data_protocol import read_rows, write_rows

CONFIGS=('baseline','synth250','synth500','synth1000','synth2000','real1000','rough500')
SEEDS=(42,43,44)
CONTRASTS=tuple((config,'baseline') for config in CONFIGS[1:6]) + (('synth500','real1000'),('synth500','rough500'))

def weights(target, count, rng):
    resamples=np.zeros((count,len(target)),dtype=np.float32)
    for label in np.unique(target):
        ids=np.flatnonzero(target==label)
        resamples[:,ids]=rng.multinomial(len(ids),np.full(len(ids),1/len(ids)),size=count)
    return resamples

def bootstrap(configs, runs, n):
    def data(split, field):
        return np.array([[[float(row[field]) for row in runs[c,s][split]] for s in SEEDS] for c in configs])
    truth=np.array([int(row['target']) for row in runs[configs[0],SEEDS[0]]['test']])
    val_truth=np.array([int(row['target']) for row in runs[configs[0],SEEDS[0]]['validation']])
    predicted=data('test','prediction').astype(int)
    loss=data('validation','loss').astype(np.float32)
    n_class=len(np.unique(truth))
    labels=np.eye(n_class,dtype=np.float32)[predicted]
    rng=np.random.default_rng(20261127)
    test_w=weights(truth,n,rng)
    val_w=weights(val_truth,n,rng)
    def counts(arr):
        return (test_w @ arr.transpose(2,0,1,3).reshape(len(truth),-1)).reshape(n,len(configs),len(SEEDS),n_class)
    total=counts(labels)
    right=counts(labels*(predicted==truth)[...,None])
    denominator=total+np.bincount(truth,minlength=n_class)
    f1=(2*right/denominator).mean(axis=(2,3))
    losses=(val_w @ loss.transpose(2,0,1).reshape(len(val_truth),-1)).reshape(n,len(configs),len(SEEDS)).mean(axis=2)/len(val_truth)
    return {'macro_f1':f1, 'validation_loss':losses}

def class_metrics(target,pred,n_class):
    confusion=np.bincount(target*n_class+pred,minlength=n_class*n_class).reshape(n_class,n_class)
    return confusion, 2*np.diag(confusion)/(confusion.sum(axis=0)+confusion.sum(axis=1))

def main(args):
    args.output.mkdir(parents=True,exist_ok=True)
    rows={}
    completed={}
    flat=[]
    curves=[]
    labels=json.loads((args.runs/'labels.json').read_text())
    for c in CONFIGS:
        for s in SEEDS:
            folder=args.runs/f'{c}_{s}'
            if not (folder/'metrics.json').exists():
                continue
            row=json.loads((folder/'metrics.json').read_text())
            flat.append(row)
            completed[c,s]=row
            rows[c,s]={k:read_rows(folder/(k+'_predictions.csv')) for k in ('test','validation')}
            curves.extend(dict(config=c,seed=s,**r) for r in read_rows(folder/'curve.csv'))
    configs=tuple(c for c in CONFIGS if all((c,s) in completed for s in SEEDS))
    if not configs:
        raise SystemExit('No configuration has three completed seeds')
    for part in ('test','validation'):
        ref=[(r['id'],r['target']) for r in rows[configs[0],SEEDS[0]][part]]
        for outputs in rows.values():
            assert ref==[(r['id'],r['target']) for r in outputs[part]]
    write_rows(args.output/'metrics.csv',flat)
    write_rows(args.output/'curves.csv',curves)

    class_rows=[]
    confusion_rows=[]
    for (c,s), outputs in rows.items():
        t=np.array([int(r['target']) for r in outputs['test']])
        p=np.array([int(r['prediction']) for r in outputs['test']])
        confusion,f1=class_metrics(t,p,len(labels))
        assert abs(f1.mean()-completed[c,s]['macro_f1'])<1e-12
        observed_loss=mean(float(r['loss']) for r in outputs['validation'])
        assert abs(observed_loss-completed[c,s]['validation_loss'])<1e-6
        class_rows.extend(dict(config=c,seed=s,label=label,f1=value) for label,value in zip(labels,f1))
        for i,real in enumerate(labels):
            for j,pred in enumerate(labels):
                confusion_rows.append(dict(config=c,seed=s,label=real,predicted=pred,count=int(confusion[i,j])))
    write_rows(args.output/'class_f1.csv',class_rows)
    write_rows(args.output/'confusions.csv',confusion_rows)
    bs=bootstrap(configs,rows,args.bootstraps)
    summary=[]
    deltas=[]
    simultaneous=[]
    for metric, matrix in bs.items():
        for idx,c in enumerate(configs):
            center=[completed[c,s][metric] for s in SEEDS]
            lo,hi=np.quantile(matrix[:,idx],[.025,.975])
            summary.append(dict(config=c,metric=metric,mean=mean(center),sd=stdev(center),lo95=float(lo),hi95=float(hi)))
        for c,b in CONTRASTS:
            if c not in configs or b not in configs:
                continue
            paired=[completed[c,s][metric]-completed[b,s][metric] for s in SEEDS]
            diffs=matrix[:,configs.index(c)]-matrix[:,configs.index(b)]
            lo,hi=np.quantile(diffs,[.025,.975])
            deltas.append(dict(config=c,reference=b,metric=metric,mean=mean(paired),sd=stdev(paired),lo95=float(lo),hi95=float(hi)))
            if c.startswith('synth') and b=='baseline':
                lo_adj,hi_adj=np.quantile(diffs,[.025/4,1-.025/4])
                simultaneous.append(dict(config=c,metric=metric,mean=mean(paired),
                                         lo95_family=float(lo_adj),hi95_family=float(hi_adj)))
    write_rows(args.output/'intervals.csv',summary)
    write_rows(args.output/'paired_intervals.csv',deltas,
                ('config','reference','metric','mean','sd','lo95','hi95'))
    write_rows(args.output/'main_family_intervals.csv',simultaneous,
               ('config','metric','mean','lo95_family','hi95_family'))
    data=dict(completed=len(rows),complete_configs=configs,bootstrap_n=args.bootstraps,summary=summary,deltas=deltas,simultaneous=simultaneous)
    (args.output/'summary.json').write_text(json.dumps(data,indent=2))
    print('Completed runs:',len(rows),'full configurations:',configs)
    plot(args.output,summary,curves)

def plot(output,results,curves):
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':9})
    names=dict(baseline='500 реал.',synth250='+250',synth500='+500',synth1000='+1000',
               synth2000='+2000',real1000='1000 реал.',rough500='+500 без\nотбора')
    counts=dict(baseline=0,synth250=250,synth500=500,synth1000=1000,synth2000=2000)
    fig,axes=plt.subplots(1,2,figsize=(8.4,2.45),layout='constrained')
    for ax,metric,axis_label,mult in ((axes[0],'macro_f1','Macro-F1, %',100),(axes[1],'validation_loss','Validation loss',1)):
        main=[r for r in results if r['metric']==metric and r['config'] in counts]
        values=mult*np.array([r['mean'] for r in main])
        lower=mult*np.array([r['lo95'] for r in main])
        upper=mult*np.array([r['hi95'] for r in main])
        x=[counts[r['config']] for r in main]
        ax.errorbar(x,values,yerr=(np.maximum(0,values-lower),np.maximum(0,upper-values)),fmt='o-',
                    color='#275579',linewidth=1.4,capsize=3)
        ax.set(xlabel='Добавлено синтетических примеров',ylabel=axis_label,xticks=list(counts.values()))
        ax.yaxis.grid(color='#dce1e4')
        ax.spines[['right','top']].set_visible(False)
    fig.savefig(output/'dose_response.png',dpi=210)
    fig,ax=plt.subplots(figsize=(7.1,3.4),layout='constrained')
    for c in CONFIGS:
        records=[r for r in curves if r['config']==c]
        steps=sorted({int(r['step']) for r in records})
        if not steps:
            continue
        vals=[mean(float(r['val_loss']) for r in records if int(r['step'])==s) for s in steps]
        ax.plot(steps,vals,marker='.',label=names[c].replace('\n',' '))
    ax.set(xlabel='Шаг дообучения',ylabel='Validation loss')
    ax.grid(axis='y',color='#dce1e4')
    ax.legend(ncol=2)
    fig.savefig(output/'validation_curves.png',dpi=190)

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--runs',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--bootstraps',type=int,default=10000)
    main(p.parse_args())
