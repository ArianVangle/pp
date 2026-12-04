"""Count response-supervised tokens and optimizer steps per condition and epoch."""
import argparse
import json
import math
from pathlib import Path

from transformers import AutoTokenizer

from common import BASE_MODEL, BASE_REVISION, build_sft_item, read_jsonl, sha256_jsonl


def main(args):
    tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL, revision=BASE_REVISION)
    result = []
    for path in sorted(Path(args.conditions).glob('*.jsonl')):
        rows = read_jsonl(path)
        target_tokens = 0
        prompt_truncated = response_truncated = 0
        for row in rows:
            _, stats = build_sft_item(row, tokenizer, args.max_prompt_length,
                                      args.max_response_length)
            target_tokens += stats['target_tokens']
            prompt_truncated += stats['prompt_truncated']
            response_truncated += stats['response_truncated']
        microbatches = math.ceil(len(rows) / args.batch_size)
        steps_per_epoch = math.ceil(microbatches / args.gradient_accumulation)
        result.append({
            'condition': path.stem, 'train_file': path.name,
            'train_sha256': sha256_jsonl(path), 'rows': len(rows),
            'optimizer_steps_per_epoch': steps_per_epoch,
            'optimizer_steps_total': int(steps_per_epoch * args.epochs),
            'response_target_tokens_per_epoch': target_tokens,
            'prompt_truncated_rows': prompt_truncated,
            'response_truncated_rows': response_truncated,
            'max_prompt_length': args.max_prompt_length,
            'max_response_length': args.max_response_length,
        })
    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    Path(args.output).write_text(json.dumps(result, indent=2, ensure_ascii=False) + '\n',
                                 encoding='utf-8')
    print(json.dumps(result, indent=2, ensure_ascii=False))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--conditions', default='instruction_tuning/conditions_corrected')
    parser.add_argument('--output', default='instruction_tuning/training_budget_corrected.json')
    parser.add_argument('--max-prompt-length', type=int, default=320)
    parser.add_argument('--max-response-length', type=int, default=192)
    parser.add_argument('--batch-size', type=int, default=2)
    parser.add_argument('--gradient-accumulation', type=int, default=4)
    parser.add_argument('--epochs', type=float, default=3)
    main(parser.parse_args())
