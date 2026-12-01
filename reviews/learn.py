"""The two studies share preprocessing, regularization selection and training."""
import warnings

import numpy as np
from sklearn.exceptions import ConvergenceWarning
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import log_loss
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import FeatureUnion

from prepare import clean

GRID = (0.25, 1, 4, 16)
DOSES = (250, 500, 1000, 2000)


def vectorizer():
    word = TfidfVectorizer(preprocessor=clean, token_pattern=r"(?u)\b[^\W_]+(?:'[^\W_]+)*\b",
                           ngram_range=(1, 2), sublinear_tf=True)
    char = TfidfVectorizer(preprocessor=clean, analyzer="char_wb", ngram_range=(3, 5),
                           sublinear_tf=True)
    return FeatureUnion([("word", word), ("char", char)])


def fit_linear(x, y, base_c):
    # sklearn uses a SUM loss with inverse penalty C; keep the mean-loss penalty fixed.
    est = LogisticRegression(C=base_c * 500 / len(y), solver="lbfgs", max_iter=1000, tol=1e-8)
    with warnings.catch_warnings():
        warnings.simplefilter("error", ConvergenceWarning)
        return est.fit(x, y)


def select_c(rows):
    text = np.array([r["text"] for r in rows])
    y = np.array([r["label"] for r in rows])
    labels = np.unique(y)
    folds = StratifiedKFold(n_splits=5, shuffle=True, random_state=19)
    predictions = {c: np.empty((len(y), len(labels))) for c in GRID}
    for train_i, valid_i in folds.split(text, y):
        vec = vectorizer()
        fit_x = vec.fit_transform(text[train_i])
        eval_x = vec.transform(text[valid_i])
        for c in GRID:
            est = fit_linear(fit_x, y[train_i], c)
            assert np.array_equal(est.classes_, labels)
            predictions[c][valid_i] = est.predict_proba(eval_x)
    losses = {c: float(log_loss(y, p, labels=labels)) for c, p in predictions.items()}
    chosen = min(GRID, key=losses.get)
    oof = labels[np.argmax(predictions[chosen], axis=1)]
    return chosen, losses, oof


def fit_predict(rows, eval_rows, base_c):
    vec = vectorizer()
    fit_x = vec.fit_transform([r["text"] for r in rows])
    est = fit_linear(fit_x, [r["label"] for r in rows], base_c)
    p = est.predict_proba(vec.transform([r["text"] for r in eval_rows]))
    labels = est.classes_
    true_idx = np.searchsorted(labels, [r["label"] for r in eval_rows])
    pred = np.argmax(p, axis=1)
    return [dict(id=r["id"], domain=r.get("domain", "banking"), target=r["label"],
                 prediction=str(labels[pred[i]]), p_true=float(p[i, true_idx[i]]))
            for i, r in enumerate(eval_rows)]
