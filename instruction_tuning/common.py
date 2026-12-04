"""Shared helpers for the instruction-tuning experiment."""
import json
import hashlib
import re
from pathlib import Path


DATASET_REVISION = 'bdd27f4d94b9c1f951818a7da7fd7aeea5dbff1a'
BASE_MODEL = 'Qwen/Qwen2.5-0.5B'
BASE_REVISION = '060db6499f32faf8b98477b0a26969ef7d8b9987'
GENERATOR_MODEL = 'Qwen/Qwen2.5-1.5B-Instruct'
GENERATOR_REVISION = '989aa7980e4cf806f80c7fef2b1adb7bc71aa306'


def read_jsonl(path):
    with Path(path).open(encoding='utf-8') as stream:
        return [json.loads(line) for line in stream if line.strip()]


def write_jsonl(path, rows):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('w', encoding='utf-8') as stream:
        for row in rows:
            stream.write(json.dumps(row, ensure_ascii=False) + '\n')


def sha256_jsonl(path):
    """Hash parsed JSONL records canonically, independent of CRLF/LF checkout settings."""
    digest = hashlib.sha256()
    for row in read_jsonl(path):
        line = json.dumps(row, ensure_ascii=False, sort_keys=True, separators=(',', ':'))
        digest.update((line + '\n').encode('utf-8'))
    return digest.hexdigest()


def sha256_file(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def normalize(text):
    return ' '.join(re.findall(r'[^\W_]+', str(text).casefold()))


def prompt_text(row):
    instruction = row['instruction'].strip()
    context = row.get('input', '').strip()
    if context:
        return (f'### Instruction:\n{instruction}\n\n'
                f'### Input:\n{context}\n\n### Response:\n')
    return f'### Instruction:\n{instruction}\n\n### Response:\n'


def encode_prompt_ids(row, tokenizer, max_prompt_length):
    """Encode a prompt while retaining its instruction prefix and response marker.

    Very long instructions keep their leading tokens. Context is shortened after
    the instruction. The response marker is tokenized separately and always kept.
    Returns (input_ids, was_truncated).
    """
    if max_prompt_length < 2:
        raise ValueError('max_prompt_length must leave room for the instruction and response marker.')
    instruction = row['instruction'].strip()
    context = row.get('input', '').strip()
    instruction_ids = tokenizer(f'### Instruction:\n{instruction}',
                                add_special_tokens=True)['input_ids']
    marker_ids = tokenizer('\n\n### Response:\n',
                           add_special_tokens=False)['input_ids']
    if context:
        context_ids = tokenizer(f'\n\n### Input:\n{context}',
                                add_special_tokens=False)['input_ids']
        body_ids = instruction_ids + context_ids
    else:
        body_ids = instruction_ids
    if len(marker_ids) >= max_prompt_length:
        raise ValueError('max_prompt_length is too small for the response marker.')
    body_budget = max_prompt_length - len(marker_ids)
    truncated = len(body_ids) + len(marker_ids) > max_prompt_length
    if len(instruction_ids) >= body_budget:
        body_ids = instruction_ids[:body_budget]
    else:
        context_budget = body_budget - len(instruction_ids)
        body_ids = instruction_ids + context_ids[:context_budget] if context else instruction_ids
    return body_ids + marker_ids, truncated


def build_sft_item(row, tokenizer, max_prompt_length, max_response_length):
    """Build response-only causal-LM labels with independent prompt/target limits."""
    if max_response_length < 2:
        raise ValueError('max_response_length must leave room for a response token and EOS.')
    prompt_ids, prompt_truncated = encode_prompt_ids(row, tokenizer, max_prompt_length)
    response_ids = tokenizer(row['output'].strip(), add_special_tokens=False)['input_ids']
    eos = [tokenizer.eos_token_id] if tokenizer.eos_token_id is not None else []
    response_budget = max_response_length - len(eos)
    response_truncated = len(response_ids) > response_budget
    targets = response_ids[:response_budget] + eos
    if not targets:
        raise ValueError(f'No response tokens remain for row {row.get("id")}')
    return {
        'input_ids': prompt_ids + targets,
        'attention_mask': [1] * (len(prompt_ids) + len(targets)),
        'labels': [-100] * len(prompt_ids) + targets,
    }, {
        'prompt_truncated': prompt_truncated,
        'response_truncated': response_truncated,
        'target_tokens': len(targets),
    }
