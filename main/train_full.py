import argparse
import fcntl
import json
import random
import time
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import f1_score
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from data_protocol import read_rows, write_rows

CONFIGS = dict(baseline=0, synth250=250, synth500=500, synth1000=1000, synth2000=2000, real1000=0, rough500=500)
SEEDS = (42,43,44)
STEPS = 125
BATCH = 20

def create_batches(rows, tokenizer, rng):
    order = list(range(len(rows)))
    rng.shuffle(order)
    bins = []
    for offset in range(0, len(order), BATCH*5):
        pool = order[offset:offset+BATCH*5]
        pool.sort(key=lambda idx: len(rows[idx][3]['input_ids']))
        bins.extend(pool[start:start+BATCH] for start in range(0,len(pool),BATCH))
    rng.shuffle(bins)
    for indices in bins:
        yield [rows[i] for i in indices]

def batches_forever(rows, tokenizer, rng):
    pending=[]
    while True:
        for batch in create_batches(rows,tokenizer,rng):
            if not pending and len(batch)==BATCH:
                yield batch
                continue
            pending.extend(batch)
            if len(pending)>=BATCH:
                yield pending[:BATCH]
                pending=pending[BATCH:]

def prepare(rows, tokenizer, mapping):
    encoded = tokenizer([r['text'] for r in rows],truncation=True,max_length=64)
    prepared = []
    for row, input_ids, mask in zip(rows,encoded['input_ids'],encoded['attention_mask']):
        prepared.append((row['id'],row['label'],mapping[row['label']],{'input_ids':input_ids,'attention_mask':mask}))
    return prepared

def tensors(rows, tokenizer, device):
    batch = tokenizer.pad([r[3] for r in rows],return_tensors='pt')
    return batch.to(device), torch.tensor([r[2] for r in rows],device=device)

@torch.no_grad()
def evaluate(model, rows, tokenizer, device, amp):
    was_training=model.training
    model.eval()
    result={}
    ordered=sorted(rows,key=lambda r: len(r[3]['input_ids']))
    for i in range(0,len(rows),48):
        records=ordered[i:i+48]
        batch, labels=tensors(records,tokenizer,device)
        with torch.autocast(device.type,dtype=torch.bfloat16,enabled=amp):
            logits=model(**batch).logits.float()
        losses=torch.nn.functional.cross_entropy(logits,labels,reduction='none').cpu().numpy()
        predicted=logits.argmax(axis=1).cpu().numpy()
        for row, loss, guess in zip(records,losses,predicted):
            result[row[0]]=dict(id=row[0], label=row[1], target=row[2], prediction=int(guess), loss=float(loss))
    if was_training:
        model.train()
    return [result[r[0]] for r in rows]

def run(config, seed, train, val, test, args, tokenizer, labels):
    root=args.output/f'{config}_{seed}'
    if (root/'metrics.json').exists():
        return
    root.mkdir(parents=True, exist_ok=True)
    device=torch.device(args.device)
    torch.manual_seed(seed)
    if device.type=='cuda':
        torch.cuda.manual_seed_all(seed)
    model=AutoModelForSequenceClassification.from_pretrained(str(args.model),num_labels=len(labels)).to(device)
    assert all(p.requires_grad for p in model.parameters())
    model.train()
    opt=torch.optim.AdamW(model.parameters(),lr=2e-5,weight_decay=.01,fused=True)
    rng=random.Random(seed)
    step=0
    timeline=[]
    accumulated=[]
    start=time.monotonic()
    real_seen=0
    all_seen=0
    amp=not args.fp32
    print(f'Start {config} {seed} n={len(train)}',flush=True)
    for records in batches_forever(train,tokenizer,rng):
        inputs, targets=tensors(records,tokenizer,device)
        opt.zero_grad(set_to_none=True)
        with torch.autocast(device.type,dtype=torch.bfloat16,enabled=amp):
            loss=model(**inputs,labels=targets).loss
        loss.backward()
        opt.step()
        step+=1
        accumulated.append(loss.item())
        all_seen+=len(records)
        real_seen+=sum(r[0].startswith('train-') for r in records)
        if step % 25==0:
            validation=evaluate(model,val,tokenizer,device,amp)
            record=dict(step=step,train_loss=float(np.mean(accumulated)),
                        val_loss=float(np.mean([v['loss'] for v in validation])))
            timeline.append(record)
            accumulated=[]
            print(config,seed,record,f'{time.monotonic()-start:.1f}s',flush=True)
        if step>=STEPS:
            break
    test_output=evaluate(model,test,tokenizer,device,amp)
    summary=dict(config=config,seed=seed, train_size=len(train), training_examples_seen=all_seen,
                 real_examples_seen=real_seen, validation_loss=timeline[-1]['val_loss'],
                 macro_f1=float(f1_score([r['target'] for r in test_output],[r['prediction'] for r in test_output],average='macro')),
                 accuracy=float(np.mean([r['target']==r['prediction'] for r in test_output])),
                 wall_seconds=time.monotonic()-start, device=args.device, precision=('bf16' if amp else 'fp32'),
                 trainable=sum(p.numel() for p in model.parameters()),steps=step)
    write_rows(root/'train_ids.csv',[dict(id=r[0], label=r[1]) for r in train])
    write_rows(root/'validation_predictions.csv',validation)
    write_rows(root/'test_predictions.csv',test_output)
    write_rows(root/'curve.csv',timeline)
    tmp=root/'metrics.tmp'
    tmp.write_text(json.dumps(summary,indent=2))
    tmp.replace(root/'metrics.json')
    print(summary,flush=True)

def main(args):
    torch.set_num_threads(args.threads)
    torch.set_num_interop_threads(1)
    splits={k:read_rows(args.data/(k+'.csv')) for k in ('real500','extras500','validation','test')}
    tokenizer=AutoTokenizer.from_pretrained(str(args.model))
    labels=sorted({r['label'] for r in splits['real500']})
    mapping={label:i for i,label in enumerate(labels)}
    args.output.mkdir(parents=True,exist_ok=True)
    (args.output/'labels.json').write_text(json.dumps(labels,indent=2))
    prepared={k:prepare(v,tokenizer,mapping) for k,v in splits.items()}
    for config in args.configs:
        train=prepared['real500'][:]
        if config=='real1000':
            train += prepared['extras500']
        if config=='rough500' or config.startswith('synth'):
            train += prepare(read_rows(args.data/(config+'.csv')),tokenizer,mapping)
        assert len(train)==500+(500 if config=='real1000' else CONFIGS[config])
        assert len(set(r[0] for r in train))==len(train)
        lock_root=args.output/'.locks'
        lock_root.mkdir(exist_ok=True)
        for seed in args.seeds:
            with (lock_root/f'{config}_{seed}.lock').open('a') as lock:
                fcntl.flock(lock,fcntl.LOCK_EX)
                run(config,seed,train,prepared['validation'],prepared['test'],args,tokenizer,labels)

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--data',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--model',type=Path,required=True)
    p.add_argument('--threads',type=int,default=5)
    p.add_argument('--device',default='cpu')
    p.add_argument('--fp32',action='store_true')
    p.add_argument('--configs',nargs='+',choices=list(CONFIGS),default=list(CONFIGS))
    p.add_argument('--seeds',nargs='+',type=int,choices=SEEDS,default=list(SEEDS))
    main(p.parse_args())
