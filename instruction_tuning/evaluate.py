"""Generate held-out responses from the base model and each trained LoRA adapter."""
import argparse
import csv
import hashlib
import json
from pathlib import Path

import torch
from peft import PeftModel
import accelerate
import peft
import transformers
from transformers import AutoModelForCausalLM, AutoTokenizer
from evaluation_cache import is_cache_complete

from common import (BASE_MODEL, BASE_REVISION, encode_prompt_ids, read_jsonl,
                    sha256_file, sha256_jsonl)


def expected_manifest_ids(rows):
    return [str(row.get('id', '')) for row in rows]


def load_model(adapter, device, dtype):
    model = AutoModelForCausalLM.from_pretrained(
        BASE_MODEL, revision=BASE_REVISION, torch_dtype=dtype,
    ).to(device)
    if adapter:
        model = PeftModel.from_pretrained(model, adapter)
    return model.eval()


def main(args):
    if args.limit < 0:
        raise ValueError('--limit must be zero (all rows) or a positive sample size.')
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
    if not rows:
        raise ValueError('Evaluation data is empty; use --limit 0 to evaluate the full file.')
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    runs = Path(args.runs)
    targets = [('base', None)]
    for condition in args.conditions:
        for seed in args.seeds:
            targets.append((f'{condition}_{seed}', runs / f'{condition}_{seed}'))
    for name, adapter in targets:
        path = output / f'{name}.csv'
        id_hash = hashlib.sha256('\n'.join(sorted(str(row.get('id', '')) for row in rows)).encode('utf-8')).hexdigest()
        manifest_path = path.with_suffix(path.suffix + '.meta.json')
        expected_manifest = {
            'schema_version': 2, 'system': name, 'base_model': BASE_MODEL,
            'base_revision': BASE_REVISION,
            'adapter': str(adapter.name) if adapter else 'base',
            'adapter_sha256': sha256_file(adapter / 'adapter_model.safetensors') if adapter else None,
            'data_sha256': sha256_jsonl(args.data), 'n_examples': len(rows),
            'ids_sha256': id_hash, 'max_prompt_length': args.max_prompt_length,
            'max_new_tokens': args.max_new_tokens, 'batch_size': args.batch_size,
            'do_sample': False,
            'dtype': str(dtype),
            'software_versions': {
                'torch': torch.__version__, 'transformers': transformers.__version__,
                'peft': peft.__version__, 'accelerate': accelerate.__version__,
            },
        }
        if path.exists() and manifest_path.exists() and not args.overwrite:
            if is_cache_complete(path, manifest_path, expected_manifest,
                                 expected_manifest_ids(rows)):
                print('SKIP verified', path, flush=True)
                continue
            print('REGENERATE stale or incomplete', path, flush=True)
        model = load_model(adapter, device, dtype)
        records = []
        for start in range(0, len(rows), args.batch_size):
            batch = rows[start:start + args.batch_size]
            sequences = [encode_prompt_ids(row, tokenizer, args.max_prompt_length)[0]
                         for row in batch]
            input_width = max(map(len, sequences))
            input_ids = torch.full((len(sequences), input_width), tokenizer.pad_token_id,
                                   dtype=torch.long)
            attention_mask = torch.zeros_like(input_ids)
            for index, sequence in enumerate(sequences):
                input_ids[index, -len(sequence):] = torch.tensor(sequence, dtype=torch.long)
                attention_mask[index, -len(sequence):] = 1
            encoded = {'input_ids': input_ids.to(device), 'attention_mask': attention_mask.to(device)}
            with torch.inference_mode():
                generated = model.generate(
                    **encoded, max_new_tokens=args.max_new_tokens, do_sample=False,
                    pad_token_id=tokenizer.pad_token_id,
                )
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
        output_manifest = {**expected_manifest, 'predictions_sha256': sha256_file(path)}
        manifest_path.write_text(json.dumps(output_manifest, indent=2, ensure_ascii=False) + '\n',
                                 encoding='utf-8')
        del model
        if device.type == 'cuda':
            torch.cuda.empty_cache()
        print('WROTE', path, len(records), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--data', default='instruction_tuning/data/test.jsonl')
    parser.add_argument('--runs', default='instruction_tuning/runs_corrected')
    parser.add_argument('--output', default='instruction_tuning/evaluations_full_test_corrected')
    parser.add_argument('--conditions', nargs='+', default=['synthetic500', 'replay500'])
    parser.add_argument('--seeds', nargs='+', type=int, default=[42, 43, 44])
    parser.add_argument('--limit', type=int, default=0, help='Use all held-out rows by default; set a positive number only for an explicitly sampled review.')
    parser.add_argument('--max-prompt-length', type=int, default=320,
                        help='Maximum encoded prompt tokens; keeps the instruction prefix and response marker.')
    parser.add_argument('--max-new-tokens', type=int, default=192)
    parser.add_argument('--batch-size', type=int, default=4)
    parser.add_argument('--overwrite', action='store_true')
    main(parser.parse_args())
