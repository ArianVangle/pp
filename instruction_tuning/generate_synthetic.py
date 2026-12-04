"""Generate synthetic instruction-response records from training examples only."""
import argparse
import json
import random
import platform
from collections import Counter, defaultdict
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from common import (GENERATOR_MODEL, GENERATOR_REVISION, read_jsonl,
                    sha256_jsonl, write_jsonl)
from quality import validation_errors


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
    random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)
    data = Path(args.data)
    train = read_jsonl(data / 'train.jsonl')
    extra = read_jsonl(data / 'extra_real.jsonl')
    validation = read_jsonl(data / 'validation.jsonl')
    test = read_jsonl(data / 'test.jsonl')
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

    output = Path(args.output)
    raw_path = output.with_name(f'{output.stem}_generation_log.jsonl')
    if not args.append and not args.overwrite and (output.exists() or raw_path.exists()):
        raise FileExistsError(
            f'{output} or its raw log already exists; choose a new output path or pass --overwrite.'
        )
    accepted = read_jsonl(output) if args.append and output.exists() else []
    initial_count = len(accepted)
    known_prompts = [row['instruction'] + ' ' + row.get('input', '')
                     for row in train + extra + validation + test]
    for row in accepted:
        candidate = {key: row.get(key) for key in ('instruction', 'input', 'output')}
        errors = validation_errors(candidate, known_prompts,
                                   near_duplicate_threshold=args.near_duplicate_threshold)
        if errors:
            raise ValueError(f"Refusing to append to an invalid synthetic pool at {row.get('id')}: {errors}")
        known_prompts.append(candidate['instruction'] + ' ' + candidate['input'])
    accepted_ids = [str(row.get('id', '')) for row in accepted]
    numeric_ids = [int(value.rsplit('-', 1)[1]) for value in accepted_ids
                   if value.startswith('synthetic-') and value.rsplit('-', 1)[1].isdigit()]
    next_id = max(numeric_ids, default=-1) + 1
    audit = read_jsonl(raw_path) if args.append and raw_path.exists() else []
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
                encoded, attention_mask=torch.ones_like(encoded),
                max_new_tokens=args.max_new_tokens, do_sample=True,
                temperature=0.8, top_p=0.95, repetition_penalty=1.08,
                pad_token_id=tokenizer.eos_token_id,
            )
        text = tokenizer.decode(generated[0, encoded.shape[1]:], skip_special_tokens=True)
        candidates = parse_array(text)
        accepted_this_call = 0
        rejected = Counter()
        for item in candidates:
            if not isinstance(item, dict) or set(item) != {'instruction', 'input', 'output'}:
                rejected['schema_fields'] += 1
                continue
            if any(not isinstance(item.get(key), str) for key in ('instruction', 'input', 'output')):
                rejected['non_string_field'] += 1
                continue
            instruction = item['instruction'].strip()
            context = item['input'].strip()
            answer = item['output'].strip()
            candidate = {'instruction': instruction, 'input': context, 'output': answer}
            errors = validation_errors(candidate, known_prompts,
                                       near_duplicate_threshold=args.near_duplicate_threshold)
            if errors:
                rejected.update(errors)
                continue
            known_prompts.append(instruction + ' ' + context)
            accepted.append({
                'id': f'synthetic-{next_id:05d}', 'instruction': instruction,
                'input': context, 'output': answer, 'category': category, 'source': 'synthetic',
                'generation_request': len(audit) + 1, 'generation_seed': args.seed,
                'generator_model': GENERATOR_MODEL, 'generator_revision': GENERATOR_REVISION,
                'generation_log': raw_path.name, 'seed_provenance': 'recorded_in_request_log',
            })
            next_id += 1
            accepted_this_call += 1
            if len(accepted) >= args.count:
                break
        audit.append({
            'request': len(audit) + 1, 'seed': args.seed, 'category': category, 'prompt': prompt,
            'raw_output': text, 'parsed': len(candidates), 'accepted': accepted_this_call,
            'rejected_by_check': dict(rejected),
        })
        if len(audit) % 10 == 0:
            write_jsonl(output, accepted)
            write_jsonl(raw_path, audit)
            print(f'requests={len(audit)} accepted={len(accepted)}', flush=True)
    write_jsonl(output, accepted)
    write_jsonl(raw_path, audit)
    if len(accepted) < args.count:
        raise RuntimeError(f'Only generated {len(accepted)} of {args.count} requested examples; see {raw_path}.')
    import transformers
    manifest = {
        'model': GENERATOR_MODEL, 'revision': GENERATOR_REVISION,
        'seed': args.seed, 'max_new_tokens': args.max_new_tokens,
        'do_sample': True, 'temperature': 0.8, 'top_p': 0.95,
        'repetition_penalty': 1.08, 'near_duplicate_threshold': args.near_duplicate_threshold,
        'training_source_sha256': sha256_jsonl(Path(args.data) / 'train.jsonl'),
        'accepted_rows': len(accepted), 'generation_requests': len(audit),
        'new_rows_in_this_run': len(accepted) - initial_count,
        'prior_rows_without_generation_manifest': initial_count if args.append else 0,
        'seed_scope': 'new rows only' if args.append else 'all rows',
        'software_versions': {'python': platform.python_version(), 'torch': torch.__version__,
                              'transformers': transformers.__version__},
    }
    output.with_name(f'{output.stem}_manifest.json').write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False) + '\n', encoding='utf-8')
    print(json.dumps({'accepted': len(accepted), 'requests': len(audit),
                      'category_counts': dict(Counter(r['category'] for r in accepted)),
                      'generator': GENERATOR_MODEL, 'revision': GENERATOR_REVISION}, ensure_ascii=False))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--data', default='instruction_tuning/data')
    parser.add_argument('--output', default='instruction_tuning/data/synthetic_fresh.jsonl')
    parser.add_argument('--count', type=int, default=2000)
    parser.add_argument('--seed', type=int, default=1212)
    parser.add_argument('--max-requests', type=int, default=2000)
    parser.add_argument('--max-new-tokens', type=int, default=700)
    parser.add_argument('--near-duplicate-threshold', type=float, default=0.93)
    parser.add_argument('--overwrite', action='store_true',
                        help='Replace the selected output and its generation log.')
    parser.add_argument('--append', action='store_true',
                        help='Keep existing examples and continue generation until --count total rows.')
    main(parser.parse_args())
