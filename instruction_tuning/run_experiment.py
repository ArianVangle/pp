"""Run the LoRA SFT conditions with paired random seeds."""
import argparse
import json
import shutil
import subprocess
import sys
from pathlib import Path

from common import BASE_MODEL, BASE_REVISION, sha256_file, sha256_jsonl

CONDITIONS = ('real500', 'synthetic250', 'replay250', 'synthetic500', 'replay500',
              'synthetic1000', 'replay1000', 'synthetic2000', 'replay2000', 'real1000')
SEEDS = (42, 43, 44)


def main(args):
    conditions = Path(args.conditions)
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    validation_hash = sha256_jsonl(args.validation)
    output_root = output.resolve()
    manifest = []
    for condition in args.condition_names:
        train = conditions / f'{condition}.jsonl'
        if not train.exists():
            raise FileNotFoundError(train)
        for seed in args.seeds:
            run = output / f'{condition}_{seed}'
            expected = {
                'base_model': BASE_MODEL, 'base_revision': BASE_REVISION,
                'train_sha256': sha256_jsonl(train), 'validation_sha256': validation_hash,
                'seed': seed, 'epochs': args.epochs, 'batch_size': args.batch_size,
                'gradient_accumulation': args.gradient_accumulation,
                'learning_rate': args.learning_rate, 'max_length': args.max_length,
                'max_prompt_length': args.max_prompt_length,
                'max_response_length': args.max_response_length,
            }
            config_path = run / 'run_config.json'
            valid = False
            if config_path.is_file() and (run / 'adapter_config.json').is_file() \
                    and (run / 'adapter_model.safetensors').is_file() \
                    and (run / 'adapter_model.safetensors').stat().st_size > 0:
                try:
                    saved = json.loads(config_path.read_text(encoding='utf-8'))
                    valid = (all(saved.get(key) == value for key, value in expected.items())
                             and saved.get('adapter_sha256') == sha256_file(run / 'adapter_model.safetensors'))
                except (OSError, json.JSONDecodeError):
                    valid = False
            if valid:
                manifest.append({'condition': condition, 'seed': seed, 'status': 'already_complete'})
                continue
            if run.exists():
                if not args.overwrite:
                    raise RuntimeError(f'{run} is incomplete or was trained with different settings. '
                                       'Use a new --output directory or pass --overwrite.')
                if run.resolve().parent != output_root:
                    raise RuntimeError(f'Refusing to remove a run outside the selected output directory: {run}')
                shutil.rmtree(run)
            command = [sys.executable, str(Path(__file__).with_name('train_sft.py')),
                       '--train', str(train), '--output', str(run), '--seed', str(seed),
                       '--validation', str(args.validation),
                       '--epochs', str(args.epochs), '--batch-size', str(args.batch_size),
                       '--gradient-accumulation', str(args.gradient_accumulation),
                       '--learning-rate', str(args.learning_rate),
                       '--max-length', str(args.max_length),
                       '--max-prompt-length', str(args.max_prompt_length),
                       '--max-response-length', str(args.max_response_length)]
            if args.gradient_checkpointing:
                command.append('--gradient-checkpointing')
            print('RUN', condition, seed, flush=True)
            subprocess.run(command, check=True)
            manifest.append({'condition': condition, 'seed': seed, 'status': 'complete'})
            (output / 'run_manifest.json').write_text(json.dumps(manifest, indent=2) + '\n', encoding='utf-8')
    print(json.dumps(manifest, indent=2))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--conditions', default='instruction_tuning/conditions_corrected')
    parser.add_argument('--output', default='instruction_tuning/runs_corrected')
    parser.add_argument('--validation', default='instruction_tuning/data/validation.jsonl')
    parser.add_argument('--seeds', type=int, nargs='+', default=list(SEEDS))
    parser.add_argument('--epochs', type=float, default=3)
    parser.add_argument('--batch-size', type=int, default=2)
    parser.add_argument('--gradient-accumulation', type=int, default=4)
    parser.add_argument('--learning-rate', type=float, default=2e-4)
    parser.add_argument('--max-length', type=int, default=512)
    parser.add_argument('--max-prompt-length', type=int, default=320)
    parser.add_argument('--max-response-length', type=int, default=192)
    parser.add_argument('--condition-names', nargs='+', default=list(CONDITIONS))
    parser.add_argument('--overwrite', action='store_true')
    parser.add_argument('--gradient-checkpointing', action='store_true')
    main(parser.parse_args())
