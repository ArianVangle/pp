"""Generate pairs of explicitly distinguishable banking support intents with Qwen."""
import argparse
import json
import random
import sys
import time
from collections import Counter
from pathlib import Path

from llama_cpp import Llama

ROOT = Path(__file__).resolve().parents[1]
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / 'main'))
from data_protocol import normalize, read_rows, write_rows
from generate import batch_generate, extract

CUES = {
    'card_about_to_expire': 'The customer currently has a card near its printed expiry date and asks about renewal or replacement. Explicitly convey approaching expiry. Do not write about a card that was already dispatched or a delivery problem.',
    'card_arrival': 'The customer expects a physical card they already ordered and asks when it will arrive, where it is, or why it is late. Explicitly convey expected delivery of an ordered card. Do not write about expiry dates or requesting a renewal.',
}
ANGLES = {
 'card_about_to_expire': (
    'Ask whether replacement happens automatically when the current card expires soon.',
    'Ask how to request a new card because the current one is about to expire.',
    'Mention a future point in calendar time when the current card will expire and ask what to do.',
    'Ask whether the existing card remains usable until its upcoming expiry date.',
    'Mention an expiry notification, or that an expiry month is approaching, and ask for the next step.',
    'Ask about renewal in the app or whether action is needed before expiry.',
    'Ask about an upcoming expiry, with a related concern such as travel, subscriptions or an address change.',
 ),
 'card_arrival': (
    'The promised delivery date has already passed; ask where the ordered card is.',
    'Ask how to track a card that is marked dispatched or sent.',
    'Ask when a newly ordered physical card should arrive.',
    'The tracker says delivered but the card is missing; ask for help.',
    'Mention when you ordered the card and ask about delivery status.',
    'Ask about an expected arrival time for a physical replacement card already ordered or sent.',
    'Ask what to do about a delayed or missing card delivery.',
 )
}

def prompt(label, real, index):
    demos = '\n'.join(f'- {row["text"]}' for row in real)
    angle=ANGLES[label][index%len(ANGLES[label])]
    return (
        '<|im_start|>system\nWrite a numbered list of realistic banking customer chat messages. '
        'Write only the list, with a different short customer message on each line.<|im_end|>\n'
        '<|im_start|>user\n'
        f'Target: {CUES[label]}\nScenario: {angle}\n'
        f'Examples of tone only (do not copy):\n{demos}\n'
        'Write 18 new self-contained messages in natural, varied English using 5 to 17 words per line. '
        'Write one complete message with punctuation per numbered line. Start with the list.'
        '<|im_end|>\n<|im_start|>assistant\n1.'
    )

def main(a):
    pair=json.loads((HERE/'protocol.json').read_text())['pair']
    bas=read_rows(ROOT/'main/data/real500.csv')
    norm_existing={normalize(r['text']) for split in ('train','test') for r in read_rows(ROOT/f'source_csv/{split}.csv')}
    for p in (ROOT/'main/raw/candidates.csv',ROOT/'followup/rerun/synthetic.csv'):
        norm_existing.update(normalize(r['text']) for r in read_rows(p))
    output=HERE/'qwen/candidates.csv'
    log=HERE/'qwen/generation.jsonl'
    candidates=read_rows(output) if output.exists() else []
    seen=norm_existing|{normalize(r['text']) for r in candidates}
    start=max((json.loads(line)['round'] for line in log.read_text().splitlines()),default=-1)+1 if log.exists() else 0
    model=Llama(model_path=str(a.model),n_ctx=512,n_threads=a.threads,n_threads_batch=a.threads,flash_attn=True,verbose=False)
    for rnd in range(start,start+a.rounds):
        rng=random.Random(701+rnd)
        nearby={k:[r for r in bas if r['label']==k] for k in pair}
        requests=[(label,rnd*4+j,27000+rnd*8+i*4+j)
                  for i,label in enumerate(pair) for j in range(4)]
        prompts=[prompt(k,rng.sample(nearby[k],2),index) for k,index,_ in requests]
        stamp=time.monotonic()
        texts=batch_generate(model,prompts,[r[2] for r in requests],280)
        with log.open('a',encoding='utf-8') as dst:
            for (label,index,seed), query, raw in zip(requests,prompts,texts):
                request=f'{rnd}-{seed}'
                dst.write(json.dumps(dict(round=rnd,request=request,label=label,seed=seed,prompt=query,raw=raw),ensure_ascii=False)+'\n')
                for text in extract(raw):
                    key=normalize(text)
                    if key in seen:
                        continue
                    seen.add(key)
                    candidates.append(dict(id=f'target-{len(candidates)+1:04d}',text=text,label=label,request=request,source='qwen_targeted'))
        write_rows(output,candidates)
        print(rnd,len(candidates),dict(Counter(r['label'] for r in candidates)),round(time.monotonic()-stamp,1),flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--model',type=Path,required=True)
    p.add_argument('--threads',type=int,default=5)
    p.add_argument('--rounds',type=int,default=4)
    main(p.parse_args())
