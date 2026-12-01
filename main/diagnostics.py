import argparse
from collections import defaultdict
from pathlib import Path
from statistics import mean

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

from data_protocol import read_rows, write_rows

CODES=['REF','ACT','PAY','TOP','XFER','CASH','BEN','CANC','EXP','DEL']
NAMES={
    'baseline':'500 real', 'synth2000':'500 real + 2000 synthetic',
    'synth500':'500 real + 500 selected', 'rough500':'500 real + 500 unselected',
}

def main(a):
    entries=read_rows(a.results/'confusions.csv')
    labels=sorted({r['label'] for r in entries})
    columns={label:i for i,label in enumerate(labels)}
    results=defaultdict(lambda:np.zeros((len(labels),len(labels))))
    for r in entries:
        results[r['config'],int(r['seed'])][columns[r['label']],columns[r['predicted']]]=int(r['count'])
    def pooled(config):
        mat=np.mean([results[config,seed] for seed in (42,43,44)],axis=0)
        return mat/mat.sum(axis=1,keepdims=True)
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':8})
    fig,axes=plt.subplots(1,2,figsize=(9,4),layout='constrained')
    effects=[('synth2000','baseline'),('synth500','rough500')]
    differences=[]
    for ax, (c,base) in zip(axes,effects):
        delta=100*(pooled(c)-pooled(base))
        lim=max(10,np.ceil(np.abs(delta).max()/5)*5)
        im=ax.imshow(delta,cmap='RdBu_r',vmin=-lim,vmax=lim)
        fig.colorbar(im,ax=ax,label='Δ, п. п.',shrink=.8)
        ax.set_title(f'{NAMES[c]}\nминус {NAMES[base]}')
        ax.set_xticks(range(len(labels)),CODES,rotation=45,ha='right')
        ax.set_yticks(range(len(labels)),CODES)
        ax.set(xlabel='Предсказанный класс',ylabel='Эталонный класс')
        for i in range(len(labels)):
            for j in range(len(labels)):
                if abs(delta[i,j])>=2.49:
                    ax.text(j,i,f'{delta[i,j]:+.1f}',ha='center',va='center',
                            color='white' if abs(delta[i,j])>.65*lim else 'black')
                differences.append(dict(config=c,reference=base,true_label=labels[i],
                                        predicted_label=labels[j],delta_pp=float(delta[i,j])))
    fig.savefig(a.results/'confusion_differences.png',dpi=190)
    write_rows(a.results/'confusion_differences.csv',differences)
    write_rows(a.results/'label_legend.csv',[dict(code=tag,label=label) for tag,label in zip(CODES,labels)])
    metrics=read_rows(a.results/'metrics.csv')
    seen=defaultdict(list)
    values=defaultdict(list)
    for r in metrics:
        seen[r['config']].append(int(r['real_examples_seen']))
        values[r['config']].append(float(r['wall_seconds']))
    write_rows(a.results/'compute_summary.csv',[
        dict(config=k,mean_real_exposures=mean(seen[k]),mean_train_eval_cpu_seconds=mean(values[k])) for k in seen])

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--results',type=Path,required=True)
    main(p.parse_args())
