import argparse
import random
from pathlib import Path

from data_protocol import read_rows, write_rows

def sample(input_dir, output, n):
    groups={'F':read_rows(input_dir/'synth500.csv'),'R':read_rows(input_dir/'rough500.csv')}
    rng=random.Random(1417)
    work=[]
    for side, rows in groups.items():
        for label in sorted({r['label'] for r in rows}):
            work.extend((side,r) for r in rng.sample([r for r in rows if r['label']==label],n))
    rng.shuffle(work)
    blind=[]
    key=[]
    for i,(side,r) in enumerate(work,1):
        blind.append(dict(number=i,label=r['label'],text=r['text']))
        key.append(dict(number=i,variant=side,candidate_id=r['id']))
    write_rows(output/'audit_blind.csv',blind)
    write_rows(output/'audit_key.csv',key)

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--data',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--per-class',type=int,default=4)
    a=p.parse_args()
    a.output.mkdir(parents=True,exist_ok=True)
    sample(a.data,a.output,a.per_class)
