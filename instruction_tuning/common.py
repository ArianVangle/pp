"""Shared helpers for the instruction-tuning experiment."""
import json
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


def normalize(text):
    return ' '.join(re.findall(r'[^\W_]+', str(text).casefold()))


def prompt_text(row):
    instruction = row['instruction'].strip()
    context = row.get('input', '').strip()
    if context:
        return (f'### Instruction:\n{instruction}\n\n'
                f'### Input:\n{context}\n\n### Response:\n')
    return f'### Instruction:\n{instruction}\n\n### Response:\n'
