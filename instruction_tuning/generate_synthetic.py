"""Generate synthetic instruction-response records from training examples only."""
import argparse
import json
import random
from collections import Counter, defaultdict
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from common import GENERATOR_MODEL, GENERATOR_REVISION, normalize, read_jsonl, write_jsonl


def parse_array(text):
    start = text.find('[')
    if start < 0:
        return []
    try:
        value, _ = json.JSONDecoder().raw_decode(text[start:])
        return value if isinstance(value, list) else []
    except json.JSONDecodeError:
        return []


def main(args):
    train = read_jsonl(Path(args.data) / 'train.jsonl')
    groups = defaultdict(list)
    for row in train:
        groups[row['category']].append(row)
    categories = sorted(groups)
    weights = [len(groups[key]) for key in categories]
    rng = random.Random(args.seed)

    if torch.cuda.is_available():
        device = torch.device('cuda')
        dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    elif hasattr(torch.backends, 'mps') and torch.backends.mps.is_available():
        device, dtype = torch.device('mps'), torch.float16
    else:
        device, dtype = torch.device('cpu'), torch.float32
    tokenizer = AutoTokenizer.from_pretrained(GENERATOR_MODEL, revision=GENERATOR_REVISION)
    model = AutoModelForCausalLM.from_pretrained(
        GENERATOR_MODEL, revision=GENERATOR_REVISION, torch_dtype=dtype,
    ).to(device).eval()

    known_prompts = {normalize(row['instruction'] + ' ' + row.get('input', '')) for row in train}
    accepted = []
    audit = []
    output = Path(args.output)
    raw_path = output.with_name('synthetic_generation_log.jsonl')
    raw_path.parent.mkdir(parents=True, exist_ok=True)
    while len(accepted) < args.count and len(audit) < args.max_requests:
        category = rng.choices(categories, weights=weights, k=1)[0]
        demonstrations = rng.sample(groups[category], min(3, len(groups[category])))
        examples = [{k: row.get(k, '') for k in ('instruction', 'input', 'output')} for row in demonstrations]
        prompt = (
            'Create four new, distinct instruction-following examples in the same broad task category as the examples. '
            'Do not copy or paraphrase any example. Each item must be answerable from its instruction and input alone. '
            'Return only a valid JSON array. Every item must have exactly the string fields '
            '"instruction", "input", and "output". Keep answers concise and do not invent personal data.\n'
            f'Category: {category}\nExamples:\n{json.dumps(examples, ensure_ascii=False)}'
        )
        messages = [
            {'role': 'system', 'content': 'You create high-quality instruction-response training examples.'},
            {'role': 'user', 'content': prompt},
        ]
        encoded = tokenizer.apply_chat_template(messages, return_tensors='pt', add_generation_prompt=True)
        # Recent Transformers versions return a BatchEncoding here, while older
        # versions returned the input tensor directly.
        if hasattr(encoded, 'input_ids'):
            encoded = encoded.input_ids
        encoded = encoded.to(device)
        with torch.inference_mode():
            generated = model.generate(
                encoded, max_new_tokens=args.max_new_tokens, do_sample=True,
                temperature=0.8, top_p=0.95, repetition_penalty=1.08,
                pad_token_id=tokenizer.eos_token_id,
            )
        text = tokenizer.decode(generated[0, encoded.shape[1]:], skip_special_tokens=True)
        candidates = parse_array(text)
        accepted_this_call = 0
        for item in candidates:
            if not isinstance(item, dict):
                continue
            instruction = str(item.get('instruction', '')).strip()
            context = str(item.get('input', '')).strip()
            answer = str(item.get('output', '')).strip()
            key = normalize(instruction + ' ' + context)
            if (not instruction or not answer or len(instruction.split()) < 4
                    or len(answer.split()) < 2 or len(answer.split()) > 300
                    or not key or key in known_prompts):
                continue
            known_prompts.add(key)
            accepted.append({
                'id': f'synthetic-{len(accepted):05d}', 'instruction': instruction,
                'input': context, 'output': answer, 'category': category, 'source': 'synthetic',
            })
            accepted_this_call += 1
            if len(accepted) >= args.count:
                break
        audit.append({
            'request': len(audit), 'category': category, 'prompt': prompt,
            'raw_output': text, 'parsed': len(candidates), 'accepted': accepted_this_call,
        })
        if len(audit) % 10 == 0:
            write_jsonl(output, accepted)
            write_jsonl(raw_path, audit)
            print(f'requests={len(audit)} accepted={len(accepted)}', flush=True)
    write_jsonl(output, accepted)
    write_jsonl(raw_path, audit)
    if len(accepted) < args.count:
        raise RuntimeError(f'Only generated {len(accepted)} of {args.count} requested examples; see {raw_path}.')
    print(json.dumps({'accepted': len(accepted), 'requests': len(audit),
                      'category_counts': dict(Counter(r['category'] for r in accepted)),
                      'generator': GENERATOR_MODEL, 'revision': GENERATOR_REVISION}, ensure_ascii=False))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--data', default='instruction_tuning/data')
    parser.add_argument('--output', default='instruction_tuning/data/synthetic.jsonl')
    parser.add_argument('--count', type=int, default=1000)
    parser.add_argument('--seed', type=int, default=1212)
    parser.add_argument('--max-requests', type=int, default=2000)
    parser.add_argument('--max-new-tokens', type=int, default=700)
    main(parser.parse_args())
