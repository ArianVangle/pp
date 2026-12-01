"""Train/evaluate the fixed sentiment experiment or the archival Banking77 comparison."""
import argparse
import random
from collections import defaultdict

import numpy as np
from threadpoolctl import threadpool_limits

from learn import DOSES, fit_predict, select_c
from prepare import DATA, RESULTS, read_csv, write_csv, write_json
from score import analyze


def run(study):
    banking = study == "banking"
    folder = DATA / "banking" if banking else DATA
    out = RESULTS / study
    out.mkdir(parents=True, exist_ok=True)
    train = read_csv(folder / ("real500.csv" if banking else "train.csv"))
    extra = read_csv(folder / ("extras500.csv" if banking else "extra_real.csv"))
    assert len(train) == len(extra) == 500
    c, losses, oof = select_c(train)
    write_json(out / "selection.json", dict(base_c=c, cv_log_loss=losses,
               oof_correct=int(np.sum(oof == [r["label"] for r in train]))))
    write_csv(out / "oof.csv", [dict(id=r["id"], target=r["label"], predicted=p)
                               for r, p in zip(train, oof)])
    models = {"base": train}
    if banking:
        last = set()
        for n in DOSES:
            syn = read_csv(folder / f"synth{n}.csv")
            ids = {r["id"] for r in syn}
            assert len(ids) == len(syn) == n and last <= ids
            models[f"syn{n}"] = train + syn
            last = ids
    else:
        synth = read_csv(folder / "synthetic.csv")
        assert len({r["id"] for r in synth}) == len(synth) == 2000
        cells = defaultdict(list)
        for r in train:
            cells[(r["domain"], r["label"])].append(r)
        rng = random.Random(811)
        repeats = [rng.choice(cells[(r["domain"], r["label"])]) for r in synth]
        for n in DOSES:
            models[f"syn{n}"] = train + synth[:n]
        for n in DOSES:
            models[f"repeat{n}"] = train + repeats[:n]
    models["extra_real500"] = train + extra
    splits = {s: read_csv(folder / f"{s}.csv") for s in ("validation", "test")}
    all_eval = splits["validation"] + splits["test"]
    tags = [s for s, rows in splits.items() for _ in rows]
    assert len({r["id"] for r in all_eval}) == len(all_eval)
    eval_ids = {r["id"] for r in all_eval}
    predictions = []
    for name, train_rows in models.items():
        assert not any(r["id"] in eval_ids for r in train_rows)
        infer = fit_predict(train_rows, all_eval, c)
        predictions.extend(dict(condition=name, split=s, **r) for r, s in zip(infer, tags))
    write_csv(out / "predictions.csv", predictions)
    analyze(out)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("study", choices=("sentiment", "banking"))
    parser.add_argument("--rescore", action="store_true", help="Use the existing per-review predictions.")
    args = parser.parse_args()
    with threadpool_limits(limits=1):
        if args.rescore:
            analyze(RESULTS / args.study)
        else:
            run(args.study)
