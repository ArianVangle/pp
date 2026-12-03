"""LoRA supervised fine-tuning of a causal language model on instruction data."""
import argparse
import hashlib
import json
import random
from pathlib import Path

import torch
from peft import LoraConfig, get_peft_model
from transformers import AutoModelForCausalLM, AutoTokenizer, Trainer, TrainingArguments

from common import BASE_MODEL, BASE_REVISION, prompt_text, read_jsonl


class SFTDataset(torch.utils.data.Dataset):
    def __init__(self, rows, tokenizer, max_length):
        self.items = []
        for row in rows:
            prompt = prompt_text(row)
            prompt_ids = tokenizer(prompt, add_special_tokens=True)['input_ids']
            response_ids = tokenizer(row['output'].strip(), add_special_tokens=False)['input_ids']
            eos = [tokenizer.eos_token_id] if tokenizer.eos_token_id is not None else []
            # Keep the complete target response whenever possible. Long source
            # prompts are shortened from the left so supervision is never lost.
            if len(response_ids) + len(eos) >= max_length:
                response_ids = response_ids[:max_length - len(eos)]
                prompt_ids = []
            prompt_budget = max_length - len(response_ids) - len(eos)
            prompt_ids = prompt_ids[-prompt_budget:] if prompt_budget else []
            input_ids = prompt_ids + response_ids + eos
            labels = [-100] * len(prompt_ids) + response_ids + eos
            if all(label == -100 for label in labels):
                raise ValueError(f'No response tokens remain after truncation for row {row.get("id")}')
            self.items.append({
                'input_ids': input_ids,
                'attention_mask': [1] * len(input_ids),
                'labels': labels,
            })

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


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def main(args):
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

    rows = read_jsonl(args.train)
    validation_rows = read_jsonl(args.validation) if args.validation else []
    tokenizer = AutoTokenizer.from_pretrained(args.base_model, revision=args.base_revision)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    dataset = SFTDataset(rows, tokenizer, args.max_length)
    validation_dataset = SFTDataset(validation_rows, tokenizer, args.max_length) if validation_rows else None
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
    trainer.save_model(str(output))
    tokenizer.save_pretrained(output)
    manifest = {
        'base_model': args.base_model, 'base_revision': args.base_revision,
        'train_file': str(Path(args.train).name), 'train_sha256': sha256(args.train),
        'validation_file': str(Path(args.validation).name) if args.validation else None,
        'validation_sha256': sha256(args.validation) if args.validation else None,
        'train_rows': len(rows), 'seed': args.seed, 'epochs': args.epochs,
        'batch_size': args.batch_size, 'gradient_accumulation': args.gradient_accumulation,
        'learning_rate': args.learning_rate, 'max_length': args.max_length,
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
    parser.add_argument('--lora-rank', type=int, default=8)
    parser.add_argument('--gradient-checkpointing', action='store_true')
    main(parser.parse_args())
