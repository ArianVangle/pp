"""Generate held-out responses from the base model and each trained LoRA adapter."""
import argparse
import csv
import json
from pathlib import Path

import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

from common import BASE_MODEL, BASE_REVISION, prompt_text, read_jsonl


def load_model(adapter, device, dtype):
    model = AutoModelForCausalLM.from_pretrained(
        BASE_MODEL, revision=BASE_REVISION, torch_dtype=dtype,
    ).to(device)
    if adapter:
        model = PeftModel.from_pretrained(model, adapter)
    return model.eval()


def main(args):
    if torch.cuda.is_available():
        device = torch.device('cuda')
        dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    elif hasattr(torch.backends, 'mps') and torch.backends.mps.is_available():
        device, dtype = torch.device('mps'), torch.float32
    else:
        device, dtype = torch.device('cpu'), torch.float32
    tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL, revision=BASE_REVISION)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = 'left'
    rows = read_jsonl(args.data)
    if args.limit:
        rows = rows[:args.limit]
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    runs = Path(args.runs)
    targets = [('base', None)]
    for condition in args.conditions:
        for seed in args.seeds:
            targets.append((f'{condition}_{seed}', runs / f'{condition}_{seed}'))
    for name, adapter in targets:
        path = output / f'{name}.csv'
        if path.exists() and not args.overwrite:
            print('SKIP', path, flush=True)
            continue
        model = load_model(adapter, device, dtype)
        records = []
        for start in range(0, len(rows), args.batch_size):
            batch = rows[start:start + args.batch_size]
            prompts = [prompt_text(row) for row in batch]
            encoded = tokenizer(prompts, return_tensors='pt', padding=True,
                                truncation=True, max_length=512).to(device)
            with torch.inference_mode():
                generated = model.generate(
                    **encoded, max_new_tokens=args.max_new_tokens, do_sample=False,
                    pad_token_id=tokenizer.pad_token_id,
                )
            input_width = encoded['input_ids'].shape[1]
            for offset, row in enumerate(batch):
                answer = tokenizer.decode(
                    generated[offset, input_width:], skip_special_tokens=True,
                ).strip()
                index = start + offset
                records.append({
                    'id': row.get('id', f'test-{index:04d}'), 'condition': name,
                    'category': row.get('category', ''), 'instruction': row['instruction'],
                    'input': row.get('input', ''), 'reference': row['output'], 'response': answer,
                })
        with path.open('w', encoding='utf-8', newline='') as stream:
            writer = csv.DictWriter(stream, fieldnames=list(records[0]) if records else [])
            writer.writeheader()
            writer.writerows(records)
        del model
        if device.type == 'cuda':
            torch.cuda.empty_cache()
        print('WROTE', path, len(records), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--data', default='instruction_tuning/data/test.jsonl')
    parser.add_argument('--runs', default='instruction_tuning/runs')
    parser.add_argument('--output', default='instruction_tuning/evaluations')
    parser.add_argument('--conditions', nargs='+', default=['real500', 'synthetic500', 'replay500'])
    parser.add_argument('--seeds', nargs='+', type=int, default=[42, 43, 44])
    parser.add_argument('--limit', type=int, default=50, help='Use a fixed small sample for blinded human review; 0 means all rows.')
    parser.add_argument('--max-new-tokens', type=int, default=192)
    parser.add_argument('--batch-size', type=int, default=4)
    parser.add_argument('--overwrite', action='store_true')
    main(parser.parse_args())
