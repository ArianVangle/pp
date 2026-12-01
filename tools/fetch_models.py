"""Download pinned Hugging Face checkpoints and verify SHA-256 before use."""
import argparse
import hashlib
import shutil
import urllib.request
from pathlib import Path

DISTIL = 'https://huggingface.co/distilbert/distilbert-base-uncased/resolve/12040accade4e8a0f71eabdb258fecc2e7e948be/'
QWEN = 'https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct-GGUF/resolve/91cad51170dc346986eccefdc2dd33a9da36ead9/'
DISTIL_FILES = {
    'config.json': '69c94b0222d5d1f4b0ad027ca7416cdafb98378cbbb8305d0bf47c9365c60c83',
    'model.safetensors': '5e3f1108e3cb34ee048634875d8482665b65ac713291a7e32396fb18f6ff0063',
    'tokenizer.json': 'ce64fce797c24f68df90b40a3f74f579b336a493db14bd583fd520ea0d8c9a98',
    'tokenizer_config.json': 'a025160ef0431f1a392f6f050c1310f4c5d9fb6f275932dbccba73c4d214bf10',
    'vocab.txt': '07eced375cec144d27c900241f3e339478dec958f92fddbc551f295c992038a3',
}
QWEN_NAME = 'qwen2.5-1.5b-instruct-q4_k_m.gguf'
QWEN_HASH = '6a1a2eb6d15622bf3c96857206351ba97e1af16c30d7a74ee38970e434e9407e'


def file_sha(path):
    with path.open('rb') as file:
        return hashlib.file_digest(file, 'sha256').hexdigest()


def fetch(destination, url, expected):
    if destination.is_file() and file_sha(destination) == expected:
        print(f'Verified: {destination}')
        return
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_suffix(destination.suffix + '.partial')
    try:
        with urllib.request.urlopen(url, timeout=60) as response, temporary.open('wb') as output:
            shutil.copyfileobj(response, output, length=1024 * 1024)
        if file_sha(temporary) != expected:
            raise ValueError(f'SHA-256 did not match for {destination.name}')
        temporary.replace(destination)
    finally:
        temporary.unlink(missing_ok=True)
    print(f'Downloaded and verified: {destination}')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--destination', type=Path, default=Path('models'))
    parser.add_argument('--qwen', action='store_true', help='Also download the GGUF generator')
    args = parser.parse_args()
    for name, sha in DISTIL_FILES.items():
        fetch(args.destination / 'distilbert' / name, DISTIL + name, sha)
    if args.qwen:
        fetch(args.destination / QWEN_NAME, QWEN + QWEN_NAME, QWEN_HASH)


if __name__ == '__main__':
    main()
