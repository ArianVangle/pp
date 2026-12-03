"""Run the LoRA SFT conditions with paired random seeds."""
import argparse
import json
import subprocess
import sys
from pathlib import Path

CONDITIONS = ('real500', 'synthetic250', 'replay250', 'synthetic500', 'replay500',
              'synthetic1000', 'replay1000', 'real1000')
SEEDS = (42, 43, 44)


def main(args):
    conditions = Path(args.conditions)
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    manifest = []
    for condition in CONDITIONS:
        train = conditions / f'{condition}.jsonl'
        if not train.exists():
            raise FileNotFoundError(train)
        for seed in args.seeds:
            run = output / f'{condition}_{seed}'
            if (run / 'adapter_config.json').exists() and (run / 'run_config.json').exists():
                manifest.append({'condition': condition, 'seed': seed, 'status': 'already_complete'})
                continue
            command = [sys.executable, str(Path(__file__).with_name('train_sft.py')),
                       '--train', str(train), '--output', str(run), '--seed', str(seed),
                       '--validation', str(args.validation),
                       '--epochs', str(args.epochs), '--batch-size', str(args.batch_size),
                       '--gradient-accumulation', str(args.gradient_accumulation)]
            if args.gradient_checkpointing:
                command.append('--gradient-checkpointing')
            print('RUN', condition, seed, flush=True)
            subprocess.run(command, check=True)
            manifest.append({'condition': condition, 'seed': seed, 'status': 'complete'})
            (output / 'run_manifest.json').write_text(json.dumps(manifest, indent=2) + '\n', encoding='utf-8')
    print(json.dumps(manifest, indent=2))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--conditions', default='instruction_tuning/conditions')
    parser.add_argument('--output', default='instruction_tuning/runs')
    parser.add_argument('--validation', default='instruction_tuning/data/validation.jsonl')
    parser.add_argument('--seeds', type=int, nargs='+', default=list(SEEDS))
    parser.add_argument('--epochs', type=float, default=3)
    parser.add_argument('--batch-size', type=int, default=2)
    parser.add_argument('--gradient-accumulation', type=int, default=4)
    parser.add_argument('--gradient-checkpointing', action='store_true')
    main(parser.parse_args())
