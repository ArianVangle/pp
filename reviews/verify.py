"""Check raw partitions, predictions, paired deltas and a separate bootstrap implementation."""
from collections import Counter

import numpy as np
from sklearn.metrics import accuracy_score, f1_score

from prepare import DATA, GEN, RESULTS, key, read_csv, write_json


def verify():
    names = ("train", "extra_real", "validation", "test")
    splits = {s:read_csv(DATA / f"{s}.csv") for s in names}
    real = sum(splits.values(), [])
    assert [len(splits[s]) for s in names] == [500,500,500,1469]
    assert len({r["id"] for r in real}) == len({key(r["text"]) for r in real}) == len(real) == 2969
    synth = read_csv(DATA / "synthetic.csv")
    assert len({key(r["text"]) for r in synth}) == len({r["id"] for r in synth}) == len(synth) == 2000
    assert not {key(r["text"]) for r in splits["train"]} & {key(r["text"]) for r in synth}
    selection = read_csv(GEN / "selection.csv")
    assert len({r["id"] for r in selection}) == 2160
    assert {r["id"] for r in selection if r["reason"]=="included"} == {r["id"] for r in synth}
    for n in (250, 500, 1000, 2000):
        labels = Counter(r["label"] for r in synth[:n])
        cells = Counter((r["domain"],r["label"]) for r in synth[:n])
        assert labels == {"0":n//2,"1":n//2} and max(cells.values()) - min(cells.values()) <= 1
    checks = {}
    for study, count in (("sentiment",10), ("banking",6)):
        out = RESULTS / study
        folder = DATA if study == "sentiment" else DATA / "banking"
        eval_sets = {s:read_csv(folder / f"{s}.csv") for s in ("test","validation")}
        rr = read_csv(out / "predictions.csv")
        assert len(rr) == count * sum(map(len,eval_sets.values()))
        assert len(set((r["id"],r["split"],r["condition"]) for r in rr)) == len(rr)
        metrics = {(r["condition"],r["metric"]):float(r["estimate"]) for r in read_csv(out / "metrics.csv")}
        max_err = 0
        for cond in set(r["condition"] for r in rr):
            for split, expected in eval_sets.items():
                group = [r for r in rr if r["condition"]==cond and r["split"]==split]
                assert [r["id"] for r in expected] == [r["id"] for r in group]
                assert [r["label"] for r in expected] == [r["target"] for r in group]
                y, pred = [r["target"] for r in group], [r["prediction"] for r in group]
                if split == "test":
                    independent = {"test_macro_f1": f1_score(y,pred,average="macro"), "test_accuracy":accuracy_score(y,pred)}
                else:
                    independent = {"validation_loss": -np.log([float(r["p_true"]) for r in group]).mean()}
                for metric, val in independent.items():
                    max_err = max(max_err, abs(val - metrics[(cond,metric)]))
        for r in read_csv(out / "contrasts.csv"):
            expected = metrics[(r["condition"],r["metric"])] - metrics[(r["reference"],r["metric"])]
            max_err = max(max_err, abs(expected-float(r["delta"])))
        assert max_err < 1e-12
        checks[study] = dict(prediction_rows=len(rr), max_absolute_point_discrepancy=float(max_err))
    # Independently resample explicit pairs of binary test predictions; different seed and algorithm.
    preds = read_csv(RESULTS / "sentiment" / "predictions.csv")
    a = [r for r in preds if r["split"]=="test" and r["condition"]=="base"]
    b = [r for r in preds if r["split"]=="test" and r["condition"]=="syn1000"]
    y = np.array([int(r["target"]) for r in a])
    domain = np.array([r["domain"] for r in a])
    old = np.array([int(r["prediction"]) for r in a])
    new = np.array([int(r["prediction"]) for r in b])
    rng = np.random.default_rng(697)
    strata = [np.flatnonzero((domain==d) & (y==k)) for d in sorted(set(domain)) for k in (0,1)]
    deltas = []
    for _ in range(100):
        idx = np.hstack([rng.choice(s, size=(100,len(s)), replace=True) for s in strata])
        def f1(yp):
            t,p = y[idx],yp[idx]
            tp = ((t==1) & (p==1)).sum(axis=1)
            tn = ((t==0) & (p==0)).sum(axis=1)
            return tp/((t==1).sum(axis=1)+(p==1).sum(axis=1)) + tn/((t==0).sum(axis=1)+(p==0).sum(axis=1))
        deltas.extend(f1(new) - f1(old))
    alt = np.quantile(deltas, [.025,.975])
    primary = next(r for r in read_csv(RESULTS / "sentiment" / "contrasts.csv")
                   if (r["condition"],r["reference"],r["metric"])==("syn1000","base","test_macro_f1"))
    assert np.max(np.abs(alt - [float(primary["lo95"]),float(primary["hi95"])])) < .0025
    checks["primary_independent_bootstrap"] = dict(reps=len(deltas), lo95=float(alt[0]), hi95=float(alt[1]))
    write_json(RESULTS / "verification.json", checks)
    print(checks)


if __name__ == "__main__":
    verify()
