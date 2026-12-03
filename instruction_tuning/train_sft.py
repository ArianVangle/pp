"""LoRA supervised fine-tuning of a causal language model on instruction data."""
import argparse
import json
import math
import platform
import random
from pathlib import Path

import torch
import accelerate
import peft
import transformers
from peft import LoraConfig, get_peft_model
from transformers import AutoModelForCausalLM, AutoTokenizer, Trainer, TrainingArguments

from common import (BASE_MODEL, BASE_REVISION, build_sft_item, read_jsonl,
                    sha256_file, sha256_jsonl)


class SFTDataset(torch.utils.data.Dataset):
    def __init__(self, rows, tokenizer, max_prompt_length, max_response_length):
        self.items = []
        self.truncated_prompts = 0
        self.truncated_responses = 0
        self.target_tokens = 0
        for row in rows:
            item, stats = build_sft_item(row, tokenizer, max_prompt_length, max_response_length)
            self.truncated_prompts += int(stats['prompt_truncated'])
            self.truncated_responses += int(stats['response_truncated'])
            self.target_tokens += stats['target_tokens']
            self.items.append(item)

    def __len__(self):
        return len(self.items)

    def __getitem__(self, index):
        return self.items[index]


class SFTCollator:
    def __init__(self, tokenizer):
        self.pad = tokenizer.pad_token_id

    def __call__(self, items):
        width = max(len(item['input_ids']) for item in items)
        ids, masks, labels = [], [], []
        for item in items:
            pad = width - len(item['input_ids'])
            ids.append(item['input_ids'] + [self.pad] * pad)
            masks.append(item['attention_mask'] + [0] * pad)
            labels.append(item['labels'] + [-100] * pad)
        return {
            'input_ids': torch.tensor(ids, dtype=torch.long),
            'attention_mask': torch.tensor(masks, dtype=torch.long),
            'labels': torch.tensor(labels, dtype=torch.long),
        }


def main(args):
    if args.max_prompt_length < 2 or args.max_response_length < 2:
        raise ValueError('Prompt and response limits must each leave room for content and markers.')
    if args.max_prompt_length + args.max_response_length > args.max_length:
        raise ValueError('--max-prompt-length + --max-response-length must not exceed --max-length.')
    random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)
        dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
        device_map = 'cuda'
    elif hasattr(torch.backends, 'mps') and torch.backends.mps.is_available():
        dtype, device_map = torch.float32, 'mps'
    else:
        dtype, device_map = torch.float32, 'cpu'

    train_hash = sha256_jsonl(args.train)
    validation_hash = sha256_jsonl(args.validation) if args.validation else None
    rows = read_jsonl(args.train)
    validation_rows = read_jsonl(args.validation) if args.validation else []
    tokenizer = AutoTokenizer.from_pretrained(args.base_model, revision=args.base_revision)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    dataset = SFTDataset(rows, tokenizer, args.max_prompt_length, args.max_response_length)
    validation_dataset = (SFTDataset(validation_rows, tokenizer, args.max_prompt_length,
                                     args.max_response_length) if validation_rows else None)
    model = AutoModelForCausalLM.from_pretrained(
        args.base_model, revision=args.base_revision, torch_dtype=dtype,
    ).to(device_map)
    model.config.use_cache = False
    if args.gradient_checkpointing and device_map != 'cpu':
        model.gradient_checkpointing_enable()
        model.enable_input_require_grads()
    lora = LoraConfig(
        task_type='CAUSAL_LM', r=args.lora_rank, lora_alpha=2 * args.lora_rank,
        lora_dropout=0.05, target_modules=['q_proj', 'k_proj', 'v_proj', 'o_proj'],
        bias='none',
    )
    model = get_peft_model(model, lora)
    model.print_trainable_parameters()

    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    training = TrainingArguments(
        output_dir=str(output / 'trainer_tmp'),
        num_train_epochs=args.epochs,
        per_device_train_batch_size=args.batch_size,
        gradient_accumulation_steps=args.gradient_accumulation,
        learning_rate=args.learning_rate,
        weight_decay=0.01,
        warmup_ratio=0.03,
        lr_scheduler_type='linear',
        logging_steps=10,
        save_strategy='no',
        eval_strategy='epoch' if validation_dataset is not None else 'no',
        report_to='none',
        seed=args.seed,
        data_seed=args.seed,
        bf16=(device_map == 'cuda' and dtype == torch.bfloat16),
        fp16=(device_map == 'cuda' and dtype == torch.float16),
        gradient_checkpointing=args.gradient_checkpointing and device_map != 'cpu',
        optim='adamw_torch',
        dataloader_num_workers=0,
        remove_unused_columns=False,
    )
    trainer = Trainer(model=model, args=training, train_dataset=dataset,
                      eval_dataset=validation_dataset,
                      data_collator=SFTCollator(tokenizer))
    result = trainer.train()
    if sha256_jsonl(args.train) != train_hash:
        raise RuntimeError('Training JSONL changed during the run; refusing to save an unverifiable manifest.')
    if args.validation and sha256_jsonl(args.validation) != validation_hash:
        raise RuntimeError('Validation JSONL changed during the run; refusing to save an unverifiable manifest.')
    trainer.save_model(str(output))
    adapter_path = output / 'adapter_model.safetensors'
    if not adapter_path.is_file():
        raise RuntimeError(f'Trainer did not save the expected LoRA weights: {adapter_path}')
    manifest = {
        'base_model': args.base_model, 'base_revision': args.base_revision,
        'train_file': str(Path(args.train).name), 'train_sha256': train_hash,
        'validation_file': str(Path(args.validation).name) if args.validation else None,
        'validation_sha256': validation_hash,
        'train_rows': len(rows), 'seed': args.seed, 'epochs': args.epochs,
        'batch_size': args.batch_size, 'gradient_accumulation': args.gradient_accumulation,
        'learning_rate': args.learning_rate, 'max_length': args.max_length,
        'max_prompt_length': args.max_prompt_length,
        'max_response_length': args.max_response_length,
        'train_prompt_truncated_rows': dataset.truncated_prompts,
        'train_response_truncated_rows': dataset.truncated_responses,
        'train_target_tokens_per_epoch': dataset.target_tokens,
        'validation_prompt_truncated_rows': validation_dataset.truncated_prompts if validation_dataset else 0,
        'validation_response_truncated_rows': validation_dataset.truncated_responses if validation_dataset else 0,
        'validation_target_tokens': validation_dataset.target_tokens if validation_dataset else 0,
        'optimizer_steps': result.global_step,
        'adapter_sha256': sha256_file(adapter_path),
        'optimizer_steps_per_epoch': math.ceil(math.ceil(len(dataset) / args.batch_size)
                                               / args.gradient_accumulation),
        'software_versions': {
            'python': platform.python_version(), 'torch': torch.__version__,
            'transformers': transformers.__version__, 'peft': peft.__version__,
            'accelerate': accelerate.__version__, 'cuda_runtime': torch.version.cuda,
            'gpu': torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
        },
        'lora': {'rank': args.lora_rank, 'alpha': 2 * args.lora_rank,
                 'dropout': 0.05, 'target_modules': lora.target_modules},
        'device': device_map, 'dtype': str(dtype), 'train_metrics': result.metrics,
        'validation_metrics': [entry for entry in trainer.state.log_history if 'eval_loss' in entry],
        'response_only_loss': True,
    }
    (output / 'run_config.json').write_text(json.dumps(manifest, indent=2, default=str) + '\n', encoding='utf-8')
    print(json.dumps(manifest, indent=2, default=str))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--train', required=True)
    parser.add_argument('--validation')
    parser.add_argument('--output', required=True)
    parser.add_argument('--base-model', default=BASE_MODEL)
    parser.add_argument('--base-revision', default=BASE_REVISION)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--epochs', type=float, default=3)
    parser.add_argument('--batch-size', type=int, default=2)
    parser.add_argument('--gradient-accumulation', type=int, default=4)
    parser.add_argument('--learning-rate', type=float, default=2e-4)
    parser.add_argument('--max-length', type=int, default=512)
    parser.add_argument('--max-prompt-length', type=int, default=320)
    parser.add_argument('--max-response-length', type=int, default=192)
    parser.add_argument('--lora-rank', type=int, default=8)
    parser.add_argument('--gradient-checkpointing', action='store_true')
    main(parser.parse_args())
