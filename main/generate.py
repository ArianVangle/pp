import argparse
import json
import random
import re
import time
from collections import Counter
from pathlib import Path

from llama_cpp import llama_cpp as api
from llama_cpp import Llama
from data_protocol import DESCRIPTIONS, materialize, normalize, write_rows, read_rows

STYLES = [
    'Terse and informal phone chats, with a mix of questions and single-sentence problem statements.',
    'Polite customer support requests. Vary openings, pronouns, tenses, and punctuation.',
    'Direct questions in plain English. Include realistic context where relevant, such as a time, device, or location.',
    'Users describing what they already did or what they tried. Use first person and vary sentence structures.',
    'A mixture of concise and detailed requests using natural British and American English.',
    'Include context about a new customer, a recent transaction, or a change of circumstances only when it fits the intent.',
    'Short lower-case messages and formal questions mixed together. Vary the first words and sentence patterns.',
    'Messages from someone contacting support for the first time. Use a mix of simple words and common banking terminology.',
    'Use diverse vocabulary and avoid repeating the same banking term across every line when a natural synonym exists.',
    'Make messages sound spontaneous and personal without real names, addresses, phone numbers, or card numbers.',
]

def prompt_of(label, examples, turn):
    text = '\n'.join(f'- {item}' for item in examples)
    if turn >= 3:
        return (
            '<|im_start|>system\nWrite a numbered list of realistic banking customer chat messages. '
            'Write only the list, with a different short customer message on each line.<|im_end|>\n'
            '<|im_start|>user\n'
            f'Target intent: {DESCRIPTIONS[label]}\n'
            f'Style notes: {STYLES[turn % len(STYLES)]}\n'
            f'Three example messages to inspire you (avoid copying):\n{text}\n'
            'Generate 20 new messages of 4 to 12 words each. Each line must be a complete customer message '
            'with the exact target intent. Begin directly with the numbered list and stop after 20.'
            '<|im_end|>\n<|im_start|>assistant\n1.'
        )
    return (
        '<|im_start|>system\nYou write realistic customer messages for an English retail-banking support dataset. '
        'Follow the exact intent without answering the customer. Output only customer messages.<|im_end|>\n'
        '<|im_start|>user\n'
        f'Intent: {DESCRIPTIONS[label]}\n'
        f'Style: {STYLES[turn % len(STYLES)]}\n'
        f'Examples of the intent (do not copy):\n{text}\n'
        'Now write exactly 20 different customer messages, one per line. Make each message 4 to 18 words, '
        'vary the wording and situation, and do not add headers, commentary, bullets, or numbering.'
        '<|im_end|>\n<|im_start|>assistant\n'
    )

def make_sampler(seed):
    chain = api.llama_sampler_chain_init(api.llama_sampler_chain_default_params())
    for sampler in (api.llama_sampler_init_penalties(-1, 128, 1.08, 0.0, 0.0),
                    api.llama_sampler_init_top_k(40), api.llama_sampler_init_top_p(0.95, 1),
                    api.llama_sampler_init_temp(0.92), api.llama_sampler_init_dist(seed)):
        api.llama_sampler_chain_add(chain,sampler)
    return chain

def batch_generate(model, prompts, seeds, limit):
    params = api.llama_context_default_params()
    params.n_ctx = 512 * len(prompts)
    params.n_batch = params.n_ctx
    params.n_ubatch = 512
    params.n_threads = model.context_params.n_threads
    params.n_threads_batch = model.context_params.n_threads_batch
    params.n_seq_max = len(prompts)
    params.kv_unified = True
    context = api.llama_init_from_model(model.model,params)
    if not context:
        raise RuntimeError('llama context allocation failed')
    vocab = api.llama_model_get_vocab(model.model)
    batch = api.llama_batch_init(params.n_batch,0,1)
    samplers = [make_sampler(seed) for seed in seeds]
    inputs = [model.tokenize(prompt.encode(),add_bos=False,special=True) for prompt in prompts]
    outputs = [[] for _ in seeds]

    def set_token(slot, sequence, position, token, logits):
        batch.token[slot] = token
        batch.pos[slot] = position
        batch.n_seq_id[slot] = 1
        batch.seq_id[slot][0] = sequence
        batch.logits[slot] = int(logits)

    try:
        slot = 0
        indices = {}
        for seq, tokens in enumerate(inputs):
            assert len(tokens)+limit <= 512
            for pos, token in enumerate(tokens):
                set_token(slot,seq,pos,token,pos+1==len(tokens))
                slot += 1
            indices[seq] = slot - 1
        batch.n_tokens = slot
        if api.llama_decode(context,batch) != 0:
            raise RuntimeError('prefill failed')
        for pos in range(limit):
            next_indices = {}
            for seq, index in indices.items():
                sampled = api.llama_sampler_sample(samplers[seq],context,index)
                if api.llama_vocab_is_eog(vocab,sampled):
                    continue
                outputs[seq].append(sampled)
                slot = len(next_indices)
                set_token(slot,seq,len(inputs[seq])+pos,sampled,True)
                next_indices[seq] = slot
            if not next_indices or pos+1==limit:
                break
            batch.n_tokens = len(next_indices)
            if api.llama_decode(context,batch) != 0:
                raise RuntimeError('decode failed')
            indices = next_indices
        return [model.detokenize(seq).decode('utf-8',errors='replace') for seq in outputs]
    finally:
        for sampler in samplers:
            api.llama_sampler_free(sampler)
        api.llama_batch_free(batch)
        api.llama_free(context)

def extract(raw):
    for line in raw.split('\n'):
        text = re.sub(r'^\s*(?:[-*•]+|\d+[.)])\s*','',line).strip(' \t"“”')
        if not re.fullmatch(r"[\x20-\x7E’‘–—£€]+",text) or not 4 <= len(text.split()) <= 24:
            continue
        if not text.endswith(('?', '.', '!')) or re.search(r'https?://|\d{5,}|\S+@\S+|^(?:here are|examples?[: ])',text,re.I):
            continue
        yield text

def main(a):
    classes, splits, existing = materialize(a.data,a.work)
    target = a.work/'candidates.csv'
    prompts_log = a.work/'generation.jsonl'
    prior = read_rows(target) if target.exists() else []
    clean = existing | {normalize(r['text']) for r in prior}
    counts = Counter(r['label'] for r in prior)
    previous_rounds = [json.loads(l)['round'] for l in prompts_log.read_text().splitlines()] if prompts_log.exists() else []
    start_at = max(previous_rounds, default=-1)+1
    real = {c:[r['text'] for r in splits['real500'] if r['label']==c] for c in classes}
    model = Llama(model_path=str(a.model),n_ctx=512,n_threads=a.threads,n_threads_batch=a.threads,flash_attn=True,verbose=False)
    for turn in range(start_at,a.rounds):
        start = time.monotonic()
        active = [label for label in classes if counts[label]<a.minimum]
        if not active:
            break
        rnd = random.Random(193+turn)
        prompts = [prompt_of(label,rnd.sample(real[label],3),turn) for label in active]
        seeds = [9000+turn*100+classes.index(label) for label in active]
        response = batch_generate(model,prompts,seeds,a.tokens)
        records = []
        for label,prompt,seed,raw in zip(active,prompts,seeds,response):
            records.append(dict(round=turn,label=label,prompt=prompt,seed=seed,raw=raw))
            for line in extract(raw):
                key = normalize(line)
                if key not in clean:
                    clean.add(key)
                    counts[label]+=1
                    prior.append(dict(id=f'qwen-{classes.index(label):02}-{counts[label]:04}',text=line,label=label,round=turn,source='qwen'))
        if prior:
            temp=target.with_suffix('.tmp')
            write_rows(temp,prior)
            temp.replace(target)
        with prompts_log.open('a',encoding='utf-8') as dst:
            for record in records:
                dst.write(json.dumps(record,ensure_ascii=False)+'\n')
        print(turn, len(prior), dict(counts), f'{time.monotonic()-start:.1f}s',flush=True)

if __name__ == '__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--data',type=Path,required=True)
    p.add_argument('--work',type=Path,required=True)
    p.add_argument('--model',type=Path,required=True)
    p.add_argument('--threads',type=int,default=7)
    p.add_argument('--tokens',type=int,default=265)
    p.add_argument('--minimum',type=int,default=330)
    p.add_argument('--rounds',type=int,default=50)
    main(p.parse_args())
