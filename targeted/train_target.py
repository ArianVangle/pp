"""Train shared baselines and compare matched continuations."""
import argparse
from copy import deepcopy
import json
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT / 'main'))
from data_protocol import read_rows, write_rows
from train_full import batches_forever, evaluate, prepare, tensors

SPLITS = ('validation', 'test', 'fresh')
ARMS = ('ordinary', 'replay', 'targeted')


def optimize(model, optimizer, records, tokenizer, device):
    inputs, truth = tensors(records, tokenizer, device)
    optimizer.zero_grad(set_to_none=True)
    with torch.autocast(device.type, dtype=torch.bfloat16):
        loss = model(**inputs, labels=truth).loss
    loss.backward()
    optimizer.step()
    return float(loss.detach())


def new_model(model_path, classes, device, seed):
    torch.manual_seed(seed)
    return AutoModelForSequenceClassification.from_pretrained(
        str(model_path), num_labels=len(classes)).to(device)


def optimizer_for(model):
    return torch.optim.AdamW(model.parameters(), lr=2e-5, weight_decay=.01, fused=True)


def baseline(args, seed, classes, train, tokenizer, device):
    output = args.checkpoints / f'baseline-{seed}.pt'
    if output.exists():
        return
    model = new_model(args.model, classes, device, seed)
    assert all(param.requires_grad for param in model.parameters())
    optimizer = optimizer_for(model)
    rng = random.Random(seed)
    iterator = batches_forever(train, tokenizer, rng)
    started = time.monotonic()
    track = []
    for step in range(1, 126):
        loss = optimize(model, optimizer, next(iterator), tokenizer, device)
        track.append(dict(step=step, train_loss=loss))
        if step % 25 == 0:
            print(seed, 'baseline', step, round(time.monotonic()-started,1), flush=True)
    temp=output.with_suffix('.partial')
    torch.save({'weights': model.state_dict(), 'adamw': optimizer.state_dict()},temp)
    temp.replace(output)
    write_rows(HERE / 'results' / f'baseline_{seed}_curve.csv',track)


def extension_batches(core, supplementary, pair, seed):
    shared = core[:]
    random.Random(9500 + seed).shuffle(shared)
    extra = []
    for i, label in enumerate(pair):
        rows = [row for row in supplementary if row[1] == label]
        assert len(rows) == 125
        random.Random(7900 + seed + i).shuffle(rows)
        extra.append(rows)
    for step in range(25):
        k = step*10
        j = step*5
        yield shared[k:k+10] + extra[0][j:j+5] + extra[1][j:j+5]


def finish(args, seed, labels, train, tokenizer, device, eval_sets, pair, extras):
    path = args.checkpoints / f'baseline-{seed}.pt'
    shared = torch.load(path, map_location=device, weights_only=True)
    model = new_model(args.model, labels, device, seed)
    result = HERE / 'results'
    for arm in ('baseline', *ARMS):
        ready = result / f'{arm}_{seed}_test.csv'
        if ready.exists() and all((result/f'{arm}_{seed}_{split}.csv').exists() for split in SPLITS):
            continue
        model.load_state_dict(shared['weights'])
        opt = optimizer_for(model)
        opt.load_state_dict(deepcopy(shared['adamw']))
        torch.manual_seed(6000+seed)
        model.train()
        track = []
        seen = []
        if arm != 'baseline':
            for step, records in enumerate(extension_batches(train, extras[arm], pair, seed), start=126):
                assert len(records)==20
                track.append(dict(step=step,train_loss=optimize(model,opt,records,tokenizer,device)))
                for i,(identifier,label,*_) in enumerate(records):
                    seen.append(dict(step=step,position=i+1,role='shared' if i<10 else 'added',
                                     id=identifier,label=label))
            write_rows(result/f'{arm}_{seed}_exposure.csv',seen)
            write_rows(result/f'{arm}_{seed}_curve.csv',track)
        for split in SPLITS:
            rows = evaluate(model,eval_sets[split],tokenizer,device,True)
            write_rows(result/f'{arm}_{seed}_{split}.csv',rows)
        print(seed,arm,'completed',flush=True)


def main(args):
    torch.set_num_threads(args.threads)
    torch.set_num_interop_threads(1)
    args.checkpoints.mkdir(parents=True,exist_ok=True)
    (HERE / 'results').mkdir(exist_ok=True)
    protocol = json.loads((HERE / 'protocol.json').read_text())
    device = torch.device('cpu')
    core = read_rows(ROOT / 'main/data/real500.csv')
    labels = sorted({r['label'] for r in core})
    mapping = {key: i for i, key in enumerate(labels)}
    tokenizer = AutoTokenizer.from_pretrained(str(args.model))
    train=prepare(core,tokenizer,mapping)
    if args.stage=='baseline':
        for seed in args.seeds:
            baseline(args,seed,labels,train,tokenizer,device)
    else:
        data=HERE/'data'
        extras={arm:prepare(read_rows(data/f'{arm}.csv'),tokenizer,mapping) for arm in ARMS}
        for rows in extras.values():
            assert len(rows)==250
        eval_sets={s:prepare(read_rows(ROOT/'main/data'/f'{s}.csv'),tokenizer,mapping) for s in ('validation','test')}
        eval_sets['fresh']=prepare(read_rows(HERE/'data/fresh.csv'),tokenizer,mapping)
        for seed in args.seeds:
            finish(args,seed,labels,train,tokenizer,device,eval_sets,protocol['pair'],extras)


if __name__ == '__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage',choices=('baseline','extension'))
    parser.add_argument('--model',type=Path,required=True)
    parser.add_argument('--checkpoints',type=Path,required=True)
    parser.add_argument('--seeds',nargs='+',type=int,default=[42,43,44,45,46])
    parser.add_argument('--threads',type=int,default=4)
    main(parser.parse_args())
