"""Download and deterministically split the human-written Dolly SFT corpus."""
import argparse
import hashlib
import json
import random
import ssl
import urllib.request
from collections import defaultdict
from pathlib import Path

from common import DATASET_REVISION, normalize, write_jsonl

URL = (f'https://huggingface.co/datasets/databricks/databricks-dolly-15k/'
       f'resolve/{DATASET_REVISION}/databricks-dolly-15k.jsonl')
SIZES = {'train': 500, 'extra_real': 500, 'validation': 200, 'test': 200}


def fetch(source, cache):
    if source:
        path = Path(source)
        payload = path.read_bytes()
    else:
        cache = Path(cache)
        cache.parent.mkdir(parents=True, exist_ok=True)
        if not cache.exists():
            try:
                import certifi
                context = ssl.create_default_context(cafile=certifi.where())
            except ImportError:
                context = ssl.create_default_context()
            request = urllib.request.Request(URL, headers={'User-Agent': 'synthetic-sft-course-project/1.0'})
            with urllib.request.urlopen(request, context=context, timeout=120) as response:
                cache.write_bytes(response.read())
        path = cache
        payload = path.read_bytes()
    return path, payload


def largest_remainder(n, weights):
    total = sum(weights.values())
    raw = {key: n * value / total for key, value in weights.items()}
    quotas = {key: int(value) for key, value in raw.items()}
    remainder = n - sum(quotas.values())
    order = sorted(weights, key=lambda key: (-(raw[key] - quotas[key]), key))
    for key in order[:remainder]:
        quotas[key] += 1
    return quotas


def main(args):
    path, payload = fetch(args.source, args.cache)
    source_rows = [json.loads(line) for line in payload.decode('utf-8').splitlines() if line.strip()]
    groups = defaultdict(list)
    seen_prompts = set()
    for index, row in enumerate(source_rows):
        instruction = str(row.get('instruction', '')).strip()
        context = str(row.get('context', '')).strip()
        response = str(row.get('response', '')).strip()
        category = str(row.get('category', 'unknown')).strip()
        prompt_key = normalize(instruction + ' ' + context)
        if not instruction or not response or not prompt_key or prompt_key in seen_prompts:
            continue
        seen_prompts.add(prompt_key)
        groups[category].append({
            'id': f'dolly-{index:05d}', 'instruction': instruction, 'input': context,
            'output': response, 'category': category, 'source': 'human',
        })
    for rows in groups.values():
        random.Random(args.seed + len(rows)).shuffle(rows)

    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    remaining = {key: rows[:] for key, rows in groups.items()}
    splits = {}
    # Reserve held-out examples first; generation can only see train after this split.
    for name in ('test', 'validation', 'extra_real', 'train'):
        n = SIZES[name]
        quotas = largest_remainder(n, {key: len(rows) for key, rows in remaining.items()})
        chosen = []
        for category in sorted(remaining):
            count = quotas[category]
            chosen.extend(remaining[category][:count])
            remaining[category] = remaining[category][count:]
        random.Random(args.seed + len(name)).shuffle(chosen)
        splits[name] = chosen
        write_jsonl(output / f'{name}.jsonl', chosen)

    manifest = {
        'dataset': 'databricks/databricks-dolly-15k',
        'revision': DATASET_REVISION,
        'download_url': URL,
        'source_file': path.name,
        'source_sha256': hashlib.sha256(payload).hexdigest(),
        'license': 'CC BY-SA 3.0',
        'split_seed': args.seed,
        'split_sizes': {key: len(value) for key, value in splits.items()},
        'category_counts': {key: {c: sum(r['category'] == c for r in rows)
                                  for c in sorted(groups)} for key, rows in splits.items()},
        'prompt_overlap': False,
    }
    (output / 'manifest.json').write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + '\n', encoding='utf-8')
    print(json.dumps(manifest['split_sizes'], ensure_ascii=False))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--source', help='Optional local Dolly JSONL file; otherwise download the pinned revision.')
    parser.add_argument('--cache', default='instruction_tuning/data/raw/dolly.jsonl')
    parser.add_argument('--output', default='instruction_tuning/data')
    parser.add_argument('--seed', type=int, default=2026)
    main(parser.parse_args())
