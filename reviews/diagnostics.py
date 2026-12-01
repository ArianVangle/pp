"""Post-fit diagnostics, including shared holdout exclusions and a masked label audit."""
import argparse
from collections import Counter, defaultdict

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import f1_score
from threadpoolctl import threadpool_limits

from prepare import CONTRAST, DATA, DOMAINS, GEN, NEG, RESULTS, clean, key, read_csv, tokens, write_csv, write_json
from score import ci, score_split


def audit():
    keys = {r["item"]: r for r in read_csv(GEN / "audit_key.csv")}
    labels = read_csv(GEN / "audit_labels.csv")
    assert len(keys) == len(labels) == len({r["item"] for r in labels}) == 90
    totals = defaultdict(Counter)
    for r in labels:
        expected = keys[r["item"]]
        assert r["label"] in {"0", "1", "?"}
        count = totals[expected["source"]]
        count["n"] += 1
        count["unresolved"] += r["label"] == "?"
        count["agree"] += r["label"] == expected["label"]
    write_json(RESULTS / "audit_summary.json", totals)


def diagnostics():
    out = RESULTS / "sentiment"
    train = read_csv(DATA / "train.csv")
    synth = read_csv(DATA / "synthetic.csv")
    extra = read_csv(DATA / "extra_real.csv")
    validation = read_csv(DATA / "validation.csv")
    test = read_csv(DATA / "test.csv")
    evaluated = validation + test
    training_union = train + synth + extra
    texts = [r["text"] for r in training_union + evaluated]
    vec = TfidfVectorizer(preprocessor=clean, analyzer="char_wb", ngram_range=(3, 5))
    x = vec.fit_transform(texts)  # Audit only. No model or corpus is modified.
    sim = (x[len(training_union):] @ x[:len(training_union)].T).tocsr()
    src = {key(r["text"]): r["id"] for r in training_union}
    matches, exclude = [], set()
    for i, r in enumerate(evaluated):
        start, end = sim.indptr[i:i+2]
        near = sim.indices[start:end][sim.data[start:end] >= .92]
        matching_ids = {training_union[j]["id"] for j in near}
        exact = src.get(key(r["text"]))
        if exact:
            matching_ids.add(exact)
        if matching_ids:
            exclude.add(r["id"])
        matches.append(dict(id=r["id"], split="validation" if i < len(validation) else "test",
                            exact_match=int(bool(exact)), max_cosine=float(sim.data[start:end].max(initial=0)),
                            matched_ids=" ".join(sorted(matching_ids))))
    write_csv(out / "holdout_overlap.csv", matches)
    rr = read_csv(out / "predictions.csv")
    comparison = {s:[r for r in rr if r["split"] == "test" and r["condition"] == s]
                  for s in ("base", "syn1000")}
    clean_test = {name:[r for r in rows if r["id"] not in exclude] for name, rows in comparison.items()}
    scores = score_split(clean_test, validation=False)
    base, samp_base = scores[("base","test_macro_f1")]
    aug, samp_aug = scores[("syn1000","test_macro_f1")]
    lo, hi = ci(samp_aug - samp_base)
    test_by_id = {r["id"]: r for r in test}
    base_by_id = {r["id"]: r for r in comparison["base"]}
    aug_by_id = {r["id"]: r for r in comparison["syn1000"]}
    covered_base = {w for r in train for w in tokens(r["text"])}
    covered_aug = {w for r in synth[:1000] for w in tokens(r["text"])}
    test_words = [w for r in test for w in tokens(r["text"])]
    novel_types = set(test_words) - covered_base
    ana = dict(test_clean_n=len(clean_test["base"]), validation_overlap=sum(r["id"] in exclude for r in validation),
               test_overlap=len(test)-len(clean_test["base"]), all_exact=sum(r["exact_match"] for r in matches),
               clean_primary_delta=aug-base, clean_primary_lo95=lo, clean_primary_hi95=hi,
               test_oov_types=len(novel_types), oov_types_covered_by_syn1000=len(novel_types & covered_aug),
               test_tokens=len(test_words), test_oov_tokens=sum(w not in covered_base for w in test_words),
               recovered_oov_tokens=sum(w not in covered_base and w in covered_aug for w in test_words))
    write_json(out / "diagnostics.json", ana)
    groups = {"all":test}
    groups.update({d:[r for r in test if r["domain"] == d] for d in DOMAINS})
    groups["negation"] = [r for r in test if NEG.search(clean(r["text"]))]
    groups["contrast"] = [r for r in test if CONTRAST.search(clean(r["text"]))]
    descriptions = []
    for g, group in groups.items():
        a = [base_by_id[r["id"]]["prediction"] for r in group]
        b = [aug_by_id[r["id"]]["prediction"] for r in group]
        y = [r["label"] for r in group]
        descriptions.append(dict(group=g, n=len(group), baseline_f1=f1_score(y, a, average="macro"),
                            syn1000_f1=f1_score(y, b, average="macro"),
                            corrected=sum(i!=t and j==t for i,j,t in zip(a,b,y)),
                            newly_wrong=sum(i==t and j!=t for i,j,t in zip(a,b,y))))
    write_csv(out / "subgroups.csv", descriptions)
    flips = []
    for r in comparison["base"]:
        new = aug_by_id[r["id"]]
        if r["prediction"] != new["prediction"]:
            origin = test_by_id[r["id"]]
            flips.append(dict(id=r["id"], domain=r["domain"], target=r["target"], baseline=r["prediction"],
                              syn1000=new["prediction"], text=origin["text"]))
    if flips:
        write_csv(out / "changed_predictions.csv", flips)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--audit", action="store_true")
    with threadpool_limits(1):
        if ap.parse_args().audit:
            audit()
        else:
            diagnostics()
