"""Rescore paired predictions. All confidence limits come from held-out observations."""
from collections import defaultdict

import numpy as np
from sklearn.metrics import f1_score

from prepare import read_csv, write_csv

BOOT_REPS = 10000


def score_split(conditions, validation):
    """Return point and bootstrap scores. Counts are drawn once per replicate for all models."""
    ref = next(iter(conditions.values()))
    ids = [r["id"] for r in ref]
    truth = np.array([r["target"] for r in ref])
    labels = np.unique(truth)
    n_labels = len(labels)
    true_n = np.array([(truth == label).sum() for label in labels])
    strata = defaultdict(list)
    for i, r in enumerate(ref):
        strata[(r["domain"], r["target"])].append(i)
    design = []
    independent = []
    for rows in conditions.values():
        assert [r["id"] for r in rows] == ids
        assert all((r["target"], r["domain"]) == (a["target"], a["domain"]) for r, a in zip(rows, ref))
        if validation:
            p = np.array([float(r["p_true"]) for r in rows])
            assert np.all((p > 0) & (p <= 1))
            design.append(-np.log(p))
            independent.append(-np.log(p).mean())
        else:
            pred = np.array([r["prediction"] for r in rows])
            assert set(pred) <= set(labels)
            for label in labels:
                design.extend([(pred == label) & (truth == label), pred == label])
            independent.append(f1_score(truth, pred, labels=labels, average="macro"))
    design = np.column_stack(design).astype(float)
    n = len(ref)

    def metrics(weighted):
        if validation:
            return {"validation_loss": weighted / n}
        counts = weighted.reshape(len(weighted), len(conditions), n_labels, 2)
        tp, predicted = counts[:, :, :, 0], counts[:, :, :, 1]
        return {"test_macro_f1": (2 * tp / (true_n + predicted)).mean(axis=2),
                "test_accuracy": tp.sum(axis=2) / n}

    points = metrics(design.sum(axis=0, keepdims=True))
    assert np.allclose(next(iter(points.values()))[0], independent, atol=1e-12)
    rng = np.random.default_rng(1207 if validation else 1208)
    blocks = defaultdict(list)
    batch = 100
    for start in range(0, BOOT_REPS, batch):
        size = min(batch, BOOT_REPS - start)
        weights = np.empty((size, n), dtype=float)
        for idx in strata.values():
            m = len(idx)
            weights[:, idx] = rng.multinomial(m, np.full(m, 1.0 / m), size=size)
        for name, values in metrics(weights @ design).items():
            blocks[name].append(values)
    scores = {}
    for m, arrays in blocks.items():
        boot = np.concatenate(arrays)
        for j, name in enumerate(conditions):
            scores[(name, m)] = (float(points[m][0, j]), boot[:, j])
    return scores


def ci(samples, corrected=False):
    tail = 0.025 / (4 if corrected else 1)
    return tuple(float(t) for t in np.quantile(samples, (tail, 1 - tail)))


def analyze(out):
    predictions = read_csv(out / "predictions.csv")
    scores = {}
    for split in ("test", "validation"):
        grouped = defaultdict(list)
        for row in predictions:
            if row["split"] == split:
                grouped[row["condition"]].append(row)
        scores.update(score_split(grouped, validation=split == "validation"))
    table, contrasts = [], []
    for (name, metric), (point, boot) in scores.items():
        lo, hi = ci(boot)
        table.append(dict(condition=name, metric=metric, estimate=point, lo95=lo, hi95=hi))
        refs = [] if name == "base" else ["base"]
        dose = name.removeprefix("syn")
        if name.startswith("syn") and (f"repeat{dose}", metric) in scores:
            refs.append(f"repeat{dose}")
        if name == "syn500":
            refs.append("extra_real500")
        if name == "syn2000":
            refs.append("syn1000")  # Descriptive increment, outside the primary comparison.
        for ref in refs:
            ref_point, ref_boot = scores[(ref, metric)]
            diff = boot - ref_boot
            lo, hi = ci(diff)
            family = name.startswith("syn") and ref == "base"
            adj_lo, adj_hi = ci(diff, corrected=True) if family else ("", "")
            contrasts.append(dict(condition=name, reference=ref, metric=metric, delta=point - ref_point,
                                  lo95=lo, hi95=hi, family_lo95=adj_lo, family_hi95=adj_hi))
    write_csv(out / "metrics.csv", table)
    write_csv(out / "contrasts.csv", contrasts)
