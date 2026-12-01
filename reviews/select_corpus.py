"""Filter against the base 500 and other candidates, then interleave six shuffled cells."""
import random
from collections import Counter, defaultdict

from sklearn.feature_extraction.text import TfidfVectorizer

from prepare import DATA, DOMAINS, GEN, RESULTS, clean, key, profile, read_csv, write_csv, write_json

SEED = 809
THRESHOLD = 0.92


def audit_sheet(train, synthetic):
    rng = random.Random(401)
    selected = []
    for source, rows, size in [("synthetic", synthetic, 10), ("train", train, 5)]:
        for domain in DOMAINS:
            for label in ("0", "1"):
                cell = [r for r in rows if r["domain"] == domain and str(r["label"]) == label]
                selected.extend((source, r) for r in rng.sample(cell, size))
    rng.shuffle(selected)
    mask, answer = [], []
    for i, (source, row) in enumerate(selected, 1):
        item = f"A{i:03}"
        mask.append(dict(item=item, text=row["text"]))
        answer.append(dict(item=item, source=source, original_id=row["id"], label=row["label"]))
    write_csv(GEN / "audit_blind.csv", mask)
    write_csv(GEN / "audit_key.csv", answer)


def main():
    train = read_csv(DATA / "train.csv")
    candidates = []
    for d in DOMAINS:
        for word, label in (("positive", "1"), ("negative", "0")):
            lines = (GEN / f"{d}_{word}.txt").read_text(encoding="utf-8").splitlines()
            assert len(lines) == 360 and all(x.strip() for x in lines), (d, word, len(lines))
            for i, line in enumerate(lines, 1):
                candidates.append(dict(id=f"gen-{d}-{label}-{i:03}", domain=d, label=label, text=line.strip()))
    rng = random.Random(SEED)
    rng.shuffle(candidates)
    rows = train + candidates
    vec = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), preprocessor=clean)
    x = vec.fit_transform([r["text"] for r in rows])
    # Query the same fixed vector space for all candidates. Never compare to validation/test here.
    sim = (x[len(train):] @ x.T).tocsr()
    seen = set(key(r["text"]) for r in train)
    accepted_indices = set(range(len(train)))
    cells = defaultdict(list)
    decisions = []
    for i, r in enumerate(candidates):
        kk = key(r["text"])
        reason = "eligible"
        if kk in seen:
            reason = "exact_duplicate"
        else:
            a, b = sim.indptr[i:i + 2]
            matches = sim.indices[a:b][sim.data[a:b] >= THRESHOLD]
            if any(int(j) in accepted_indices for j in matches):
                reason = "near_duplicate"
        if reason == "eligible":
            accepted_indices.add(len(train) + i)
            seen.add(kk)
            cells[(r["domain"], r["label"])].append(r)
        decisions.append(dict(id=r["id"], reason=reason))
    # One positive and one negative for each successive domain, cycling across domains.
    # This balances every even prefix by label and differs by at most one per domain/label cell.
    synthetic = []
    domains = list(DOMAINS)
    rng.shuffle(domains)
    for pair in range(1000):
        d = domains[pair % len(domains)]
        for label in ("0", "1"):
            synthetic.append(cells[(d, label)][pair // len(domains)])
    included = {r["id"] for r in synthetic}
    for row in decisions:
        if row["reason"] == "eligible":
            row["reason"] = "included" if row["id"] in included else "beyond_quota"
    write_csv(DATA / "synthetic.csv", synthetic)
    write_csv(GEN / "selection.csv", decisions)
    write_json(RESULTS / "generation_summary.json",
               dict(candidates=len(candidates), decisions=dict(Counter(d["reason"] for d in decisions)),
                    counts={str(n):dict(Counter(r["domain"] + "/" + r["label"] for r in synthetic[:n]))
                            for n in (250, 500, 1000, 2000)}, profile=profile(synthetic)))
    audit_sheet(train, synthetic)


if __name__ == "__main__":
    main()
