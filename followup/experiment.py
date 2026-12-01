import argparse
import csv
import hashlib
import importlib.metadata
import json
import platform
import random
import re
import sys
import time
from datetime import datetime, timezone
from collections import Counter, defaultdict
from pathlib import Path

SEEDS = list(range(42, 52))
COUNTS = [0, 250, 500, 1000, 2000]
DESCRIPTIONS = {
    'Refund_not_showing_up': 'A merchant confirmed a card refund, but the customer cannot see it credited yet.',
    'activate_my_card': 'The customer asks how to activate the physical card after receiving it.',
    'age_limit': 'The customer asks what minimum age is required to open an account or get a card.',
    'apple_pay_or_google_pay': 'The customer asks whether or how they can link their card to Apple Pay or Google Pay.',
    'atm_support': 'The customer asks which ATMs are supported when withdrawing cash with their card.',
    'automatic_top_up': 'The customer asks how to enable, disable, or manage automatic balance top-ups.',
    'balance_not_updated_after_bank_transfer': 'The customer sent a bank transfer into their own account, but the balance has not updated.',
    'balance_not_updated_after_cheque_or_cash_deposit': 'The customer deposited cash or a cheque to their account, but the balance has not updated.',
    'beneficiary_not_allowed': 'The customer cannot add or send to a transfer recipient the app says is not allowed.',
    'cancel_transfer': 'The customer wants to cancel, stop, or recall a bank transfer already initiated.',
}

def norm(text):
    return ' '.join(text.casefold().split())

def read_rows(path):
    with path.open(encoding='utf-8', newline='') as source:
        return list(csv.DictReader(source))

def write_csv(path, rows):
    with path.open('w', encoding='utf-8', newline='') as target:
        writer = csv.DictWriter(target, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

def sha256_file(path):
    digest = hashlib.sha256()
    with path.open('rb') as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(chunk)
    return digest.hexdigest()

def split_data(path):
    grouped = defaultdict(list)
    for split in ['test', 'train']:
        for index, row in enumerate(read_rows(path / (split + '.csv'))):
            grouped[norm(row['text'])].append({
                'id': f'{split}-{index}', 'text': row['text'].strip(), 'label': row['category'],
            })
    clean = {split: defaultdict(list) for split in ('train', 'test')}
    real_texts = set(grouped)
    for group in grouped.values():
        if len({row['label'] for row in group}) == 1:
            row = group[0]
            clean[row['id'].split('-')[0]][row['label']].append(row)
    # Class set was fixed from the original pilot. The revised evaluation holds
    # out the unused remainder of official train, avoiding a second look at the
    # official test set that was already inspected in the pilot.
    classes = sorted(DESCRIPTIONS)
    assert all(len(clean['train'][label]) >= 71 for label in classes)
    rng = random.Random(42)
    splits = {key: [] for key in ['train', 'validation', 'test']}
    for label in classes:
        rows = clean['train'][label][:]
        rng.shuffle(rows)
        splits['train'].extend(rows[:50])
        splits['validation'].extend(rows[50:70])
        splits['test'].extend(rows[70:])
    return classes, splits, real_texts

def generate(args, classes, splits, seen):
    from llama_cpp import Llama

    model = Llama(model_path=args.qwen, n_ctx=1800, n_threads=args.threads, n_threads_batch=args.threads, seed=42, verbose=False)
    pool_path = args.work / 'qwen_pool.csv'
    pool = read_rows(pool_path) if pool_path.exists() else []
    seen = seen | {norm(row['text']) for row in pool}
    per_label = Counter(row['label'] for row in pool)
    rng = random.Random(431)
    styles = [
        'Use short, conversational mobile chat messages with a mix of questions and problem statements.',
        'Vary sentence structure, British and American spelling where applicable, and degrees of formality.',
        'Include terse messages, messages with a concrete detail, and politely worded support requests.',
        'Vary the opening words and end punctuation. Use natural phrasing from different customer perspectives.',
    ]
    for attempt in range(args.rounds):
        for label in classes:
            if per_label[label] >= args.per_class:
                continue
            examples = rng.sample([row['text'] for row in splits['train'] if row['label'] == label], 3)
            prompt = (
                f'Write 24 different short English messages from bank customers for this exact intent: {DESCRIPTIONS[label]} '
                f'{styles[attempt % len(styles)]} Each message must match that intent unambiguously. '
                'Do not write answers, explanations, labels, numbering, bullets, or quotation marks. Write one message per line. '
                'Use 5 to 22 words in each message. Do not copy these real examples.\n' + '\n'.join(examples)
            )
            result = model.create_chat_completion(
                messages=[{'role': 'user', 'content': prompt}],
                max_tokens=365, temperature=0.9, top_p=0.95, repeat_penalty=1.11, seed=4200 + 97 * attempt + classes.index(label),
            )
            for candidate in result['choices'][0]['message']['content'].splitlines():
                text = re.sub(r'^\s*(?:[-*•]+|\d+[.)])\s*', '', candidate).strip(' \t"“”')
                if not quality(text, label) or norm(text) in seen:
                    continue
                if per_label[label] >= args.per_class:
                    break
                seen.add(norm(text))
                per_label[label] += 1
                pool.append({'id': f'qwen-{label}-{per_label[label]:03}', 'text': text, 'label': label})
            if pool:
                write_csv(pool_path, pool)
            print(attempt + 1, label, per_label[label], sum(per_label.values()), flush=True)
        if min(per_label[label] for label in classes) >= args.per_class:
            return

def quality(text, label):
    if not 5 <= len(text.split()) <= 24 or not re.fullmatch(r"[\x20-\x7E’‘–—£€]+", text):
        return False
    if re.search(r'https?://|\d{6,}|\S+@\S+|^here (are|is)', text, flags=re.I):
        return False
    markers = {
        'Refund_not_showing_up': r'refund|reimburs',
        'activate_my_card': r'activat|activation',
        'age_limit': r'age|years? old|minor|under.?18|teen|over.?18|[0-9]{2}',
        'apple_pay_or_google_pay': r'apple pay|google pay|google wallet|apple wallet|gpay',
        'atm_support': r'\batms?\b|cash.?point|cash machine',
        'automatic_top_up': r'automat|\bauto\b|recurring',
        'balance_not_updated_after_bank_transfer': r'transfer|wire',
        'balance_not_updated_after_cheque_or_cash_deposit': r'cash|cheque|check',
        'beneficiary_not_allowed': r'beneficiar|recipient|payee',
        'cancel_transfer': r'cancel|stop|recall|revers|undo',
    }
    return re.search(markers[label], text, flags=re.I) is not None

def make_train_features(args, splits, all_synth):
    import numpy as np
    import torch
    from transformers import AutoModel, AutoTokenizer

    torch.set_num_threads(args.threads)
    torch.set_num_interop_threads(1)
    tokenizer = AutoTokenizer.from_pretrained(args.distilbert)
    encoder = AutoModel.from_pretrained(args.distilbert).eval()
    records = [row for split in splits.values() for row in split] + all_synth
    feature_path = args.work / 'features.npz'
    metadata_path = args.work / 'features.meta.json'
    model_path = Path(args.distilbert)
    model_files = sorted(p for p in model_path.glob('*') if p.is_file()) if model_path.is_dir() else []
    model_signature = [(p.name, sha256_file(p)) for p in model_files]
    cache_payload = {
        'model_path': str(model_path.resolve()),
        'model_files': model_signature,
        'records': sorted((row['id'], row['text']) for row in records),
    }
    cache_signature = hashlib.sha256(json.dumps(cache_payload, ensure_ascii=False, sort_keys=True).encode()).hexdigest()
    features = {}
    cache_valid = False
    if feature_path.exists() and metadata_path.exists():
        try:
            cache_valid = json.loads(metadata_path.read_text(encoding='utf-8')).get('signature') == cache_signature
        except (OSError, json.JSONDecodeError):
            cache_valid = False
    if cache_valid:
        with np.load(feature_path, allow_pickle=False) as saved:
            features.update(zip(saved['ids'], saved['features']))
    elif feature_path.exists():
        print('Feature cache signature changed or missing; recomputing embeddings.', flush=True)
    new_rows = [row for row in records if row['id'] not in features]
    new_rows.sort(key=lambda row: len(row['text']))
    start = time.monotonic()
    with torch.inference_mode():
        for offset in range(0, len(new_rows), 32):
            batch = new_rows[offset:offset + 32]
            inputs = tokenizer([row['text'] for row in batch], padding=True, truncation=True, max_length=64, return_tensors='pt')
            states = encoder(**inputs).last_hidden_state
            features.update(zip((row['id'] for row in batch), states[:, 0].numpy().copy()))
            if offset % 256 == 0:
                print(f'Encoded {offset + len(batch)} / {len(new_rows)} in {time.monotonic() - start:.1f}s', flush=True)
    np.savez(feature_path, ids=list(features), features=np.stack(list(features.values())))
    metadata_path.write_text(json.dumps({'signature': cache_signature}, indent=2), encoding='utf-8')
    return features

def run(args, classes, splits, synthetic):
    import numpy as np
    import torch
    from sklearn.metrics import f1_score

    features = make_train_features(args, splits, synthetic)
    torch.set_num_threads(1)
    label_index = {label: idx for idx, label in enumerate(classes)}
    class_rows = {label: [row for row in synthetic if row['label'] == label] for label in classes}
    for idx, label in enumerate(classes):
        random.Random(42 + idx).shuffle(class_rows[label])

    # Matched control: replace every synthetic slot with a real example sampled
    # with replacement from the same 500-example training set. The control has
    # the same total training-set size and optimizer-step budget as augmentation.
    real_by_label = {label: [row for row in splits['train'] if row['label'] == label] for label in classes}
    replay_rows = {}
    for idx, label in enumerate(classes):
        replay_rows[label] = random.Random(9000 + idx).choices(real_by_label[label], k=200)

    def arrays(rows):
        return (torch.tensor(np.stack([features[row['id']] for row in rows])),
                torch.tensor([label_index[row['label']] for row in rows]))

    loss = torch.nn.CrossEntropyLoss()
    val_x, val_y = arrays(splits['validation'])
    test_x, test_y = arrays(splits['test'])
    metrics, curves, predictions = [], [], []
    for count in args.counts:
        assert all(len(group) >= count // 10 for group in class_rows.values()), count
        conditions = ['baseline'] if count == 0 else ['synthetic', 'real_replay']
        for condition in conditions:
            if condition == 'baseline':
                added_rows = []
            elif condition == 'synthetic':
                added_rows = [row for group in class_rows.values() for row in group[:count // 10]]
            else:
                added_rows = [row for label in classes for row in replay_rows[label][:count // 10]]
            train_x, train_y = arrays(splits['train'] + added_rows)
            for seed in args.seeds:
                torch.manual_seed(seed)
                generator = torch.Generator().manual_seed(seed)
                head = torch.nn.Sequential(torch.nn.Linear(768, 768), torch.nn.ReLU(), torch.nn.Dropout(0.2), torch.nn.Linear(768, 10))
                for layer in (head[0], head[3]):
                    torch.nn.init.normal_(layer.weight, std=0.02)
                    torch.nn.init.zeros_(layer.bias)
                optimizer = torch.optim.AdamW(head.parameters(), lr=2e-5, weight_decay=0.01)
                step = 0
                start = time.monotonic()
                while step < 500:
                    order = torch.randperm(len(train_x), generator=generator)
                    for indices in order.split(16):
                        head.train()
                        optimizer.zero_grad(set_to_none=True)
                        train_loss = loss(head(train_x[indices]), train_y[indices])
                        train_loss.backward()
                        optimizer.step()
                        step += 1
                        if step % 50 == 0:
                            head.eval()
                            with torch.inference_mode():
                                validation_loss = loss(head(val_x), val_y).item()
                                train_eval_loss = loss(head(train_x), train_y).item()
                            curves.append(dict(condition=condition, synthetic=count, seed=seed, step=step,
                                               validation_loss=validation_loss, train_loss=train_eval_loss))
                        if step == 500:
                            break
                seconds = time.monotonic() - start
                head.eval()
                with torch.inference_mode():
                    pred = head(test_x).argmax(dim=1).tolist()
                metrics.append(dict(condition=condition, synthetic=count, seed=seed, validation_loss=validation_loss,
                                    macro_f1=f1_score(test_y.tolist(), pred, average='macro'), seconds=seconds))
                for row, predicted in zip(splits['test'], pred):
                    predictions.append(dict(condition=condition, synthetic=count, seed=seed, id=row['id'],
                                            label=row['label'], prediction=classes[predicted]))
                print(metrics[-1], flush=True)
    write_csv(args.work / 'metrics.csv', metrics)
    write_csv(args.work / 'curves.csv', curves)
    write_csv(args.work / 'predictions.csv', predictions)

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('action', choices=('generate', 'prepare', 'encode', 'train'))
    parser.add_argument('--data', required=True, type=Path)
    parser.add_argument('--work', required=True, type=Path)
    parser.add_argument('--distilbert', default='distilbert/distilbert-base-uncased')
    parser.add_argument('--qwen')
    parser.add_argument('--threads', type=int, default=5)
    parser.add_argument('--rounds', type=int, default=30)
    parser.add_argument('--per-class', type=int, default=200)
    parser.add_argument('--counts', type=int, nargs='+', default=COUNTS)
    parser.add_argument('--seeds', type=int, nargs='+', default=SEEDS)
    parser.add_argument('--synth', type=Path)
    args = parser.parse_args()
    if not args.seeds or len(set(args.seeds)) != len(args.seeds):
        parser.error('--seeds must contain distinct integer values')
    args.work.mkdir(parents=True, exist_ok=True)
    classes, splits, seen = split_data(args.data)
    assert len(classes) == 10 and len(splits['train']) == 500 and len(splits['validation']) == 200
    assert len(splits['test']) >= 500
    split_texts = {name: {norm(row['text']) for row in rows} for name, rows in splits.items()}
    assert not (split_texts['train'] & split_texts['validation'])
    assert not (split_texts['train'] & split_texts['test'])
    assert not (split_texts['validation'] & split_texts['test'])
    model_path = Path(args.distilbert)
    model_files = sorted(p for p in model_path.glob('*') if p.is_file()) if model_path.is_dir() else []
    try:
        torch_version = importlib.metadata.version('torch')
    except importlib.metadata.PackageNotFoundError:
        torch_version = None
    package_versions = {}
    for package in ('transformers', 'scikit-learn', 'scipy', 'numpy', 'matplotlib'):
        try:
            package_versions[package] = importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError:
            package_versions[package] = None
    run_config = {
        'created_utc': datetime.now(timezone.utc).isoformat(),
        'python': sys.version,
        'platform': platform.platform(),
        'packages': {'torch': torch_version, **package_versions},
        'action': args.action,
        'classes': classes,
        'counts': args.counts,
        'seeds': args.seeds,
        'training': {'steps': 500, 'batch_size': 16, 'optimizer': 'AdamW', 'learning_rate': 2e-5,
                     'weight_decay': 0.01, 'encoder_frozen': True, 'max_length': 64},
        'sampling_seeds': {'synthetic_order_base': 42, 'real_replay_per_class_base': 9000},
        'dataset_sha256': {name: sha256_file(args.data / f'{name}.csv') for name in ('train', 'test')},
        'synthetic_sha256': sha256_file(args.synth) if args.synth and args.synth.exists() else None,
        'experiment_code_sha256': sha256_file(Path(__file__)),
        'model_path': str(model_path),
        'model_files_sha256': {p.name: sha256_file(p) for p in model_files},
        'split_policy': 'Fixed 10 pilot classes; 50 official-train examples/class for training, next 20/class for validation, all remaining cleaned official-train examples for the untouched follow-up test. Official test is excluded from scoring.',
        'split_seed': 42,
        'split_sizes': {name: len(rows) for name, rows in splits.items()},
    }
    (args.work / 'run_config.json').write_text(json.dumps(run_config, indent=2), encoding='utf-8')
    for key, rows in splits.items():
        write_csv(args.work / (key + '.csv'), rows)
    split_id_rows = [dict(split=split, id=row['id'], label=row['label'])
                     for split, rows in splits.items() for row in rows]
    write_csv(args.work / 'split_ids.csv', split_id_rows)
    if args.action == 'generate':
        generate(args, classes, splits, seen)
    elif args.action != 'prepare':
        synthetic = read_rows(args.synth) if args.synth else []
        assert set(row['label'] for row in synthetic) <= set(classes)
        assert len({norm(row['text']) for row in synthetic}) == len(synthetic)
        assert not seen.intersection(norm(row['text']) for row in synthetic)
        if args.action == 'encode':
            make_train_features(args, splits, synthetic)
        else:
            run(args, classes, splits, synthetic)

if __name__ == '__main__':
    main()
