"""Build the fixed UCI splits and describe the 500 training rows only."""
import csv
import hashlib
import json
import random
import re
import statistics
import unicodedata
from collections import Counter, defaultdict
from pathlib import Path
from zipfile import ZipFile

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"
RESULTS = ROOT / "results"
GEN = ROOT / "generation"
DOMAINS = {"products": "amazon_cells", "films": "imdb", "restaurants": "yelp"}
SOURCE_SHA = "afc26626d710899948693e1a61405dce197f57ffa719fa1130d346b4cc095343"
WORD = re.compile(r"[^\W_]+(?:'[^\W_]+)*", re.UNICODE)
NEG = re.compile(r"\b(?:not|no|never|nothing|neither|hardly|barely|without|\w+n't)\b", re.I)
CONTRAST = re.compile(r"\b(?:but|though|although|however|yet|despite|except)\b", re.I)


def clean(text):
    return unicodedata.normalize("NFKC", text).replace("’", "'").replace("‘", "'").lower()


def tokens(text):
    return WORD.findall(clean(text))


def key(text):
    return " ".join(WORD.findall(clean(text).replace("'", "")))


def read_csv(path):
    with path.open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def write_csv(path, rows):
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def write_json(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def profile(rows):
    streams = [tokens(r["text"]) for r in rows]
    docs = Counter(t for s in streams for t in set(s))
    return dict(n=len(rows), positive=sum(int(r["label"]) for r in rows),
                median_words=statistics.median(map(len, streams)),
                short_le5=sum(len(t) <= 5 for t in streams),
                negation=sum(bool(NEG.search(clean(r["text"]))) for r in rows),
                contrast=sum(bool(CONTRAST.search(clean(r["text"]))) for r in rows),
                vocabulary=len(docs), words_in_one_document=sum(n == 1 for n in docs.values()))


def main():
    RESULTS.mkdir(exist_ok=True)
    zip_path = DATA / "uci_sentences.zip"
    assert hashlib.sha256(zip_path.read_bytes()).hexdigest() == SOURCE_SHA
    groups = defaultdict(list)
    with ZipFile(zip_path) as z:
        for domain, name in DOMAINS.items():
            raw = z.read("sentiment labelled sentences/" + name + "_labelled.txt").decode("utf-8-sig")
            lines = raw.rstrip("\r\n").split("\n")
            assert len(lines) == 1000
            for number, line in enumerate(lines, 1):
                text, label = line.rsplit("\t", 1)
                assert label.strip() in {"0", "1"}
                row = dict(id=f"{domain}-{number:04}", domain=domain, label=int(label.strip()), text=" ".join(text.split()))
                groups[key(text)].append(row)
    pool = []
    conflicts = copies = 0
    for k in sorted(groups):
        rows = groups[k]
        if len({r["label"] for r in rows}) > 1:
            conflicts += len(rows)
            continue
        pool.append(rows[0])
        copies += len(rows) - 1
    random.Random(77).shuffle(pool)
    splits = {"train": pool[:500], "extra_real": pool[500:1000],
              "validation": pool[1000:1500], "test": pool[1500:]}
    for name, rows in splits.items():
        write_csv(DATA / (name + ".csv"), rows)
    write_json(RESULTS / "split_summary.json", dict(raw=3000, conflicts_removed=conflicts,
               duplicate_rows_removed=copies, seed=77, sizes={s:len(r) for s,r in splits.items()}))
    train = splits["train"]
    groups_train = dict(all=profile(train))
    for domain in DOMAINS:
        groups_train[domain] = profile([r for r in train if r["domain"] == domain])
    write_json(RESULTS / "train_profile.json", groups_train)
    print(json.dumps(groups_train, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
