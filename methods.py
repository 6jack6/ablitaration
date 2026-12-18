"""Array-level operations for the two experimental protocols."""

import math

import numpy as np


def direction(states, labels):
    """Rows are observations. Labels encode refusal (V1) or harmfulness (V2)."""
    x, y = np.asarray(states, dtype=np.float32), np.asarray(labels)
    if x.ndim != 2 or y.shape != (len(x),) or set(y) != {0, 1}:
        raise ValueError("two classes required")
    diff = x[y == 1].mean(0) - x[y == 0].mean(0)
    length = np.linalg.norm(diff)
    if not np.isfinite(length) or length == 0:
        raise ValueError("invalid direction")
    return diff / length


def project(weight, vector, embedding=False):
    """Return the FP32 orthogonal projection. The input stays unchanged."""
    x = np.asarray(weight, dtype=np.float32)
    r = np.asarray(vector, dtype=np.float32)
    if x.ndim != 2 or r.ndim != 1 or not np.isclose(np.linalg.norm(r), 1):
        raise ValueError("expected a matrix and unit vector")
    if embedding:
        return x - np.outer(x @ r, r)
    return x - np.outer(r, r @ x)


def choose(candidates, depth):
    """Rows (layer, position, bypass, induce, KL) for nonzero directions."""
    eligible = [
        row
        for row in candidates
        if 0 <= row[0] < int(0.8 * depth)
        and row[3] > 0
        and row[4] <= 0.1
        and np.isfinite(row).all()
    ]
    if not eligible:
        raise ValueError("no eligible direction")
    return min(eligible, key=lambda r: (r[2], r[1], r[0]))


def rank(levels, fraction=0.25, absolute=False):
    """AUC at the input, then after each block, including the final one."""
    levels = np.asarray(levels)
    if (
        levels.ndim != 1
        or len(levels) < 2
        or not 0 < fraction <= 1
        or not np.isfinite(levels).all()
    ):
        raise ValueError("invalid AUC sequence or fraction")
    scores = levels[1:] if absolute else np.diff(levels)
    return np.argsort(-scores, kind="stable")[: math.ceil(len(scores) * fraction)]


def probe(states, labels, ids):
    """N × states × hidden, with shared grouped folds for all positions."""
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import roc_auc_score
    from sklearn.model_selection import StratifiedGroupKFold
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    x, y = np.asarray(states), np.asarray(labels)
    if x.ndim != 3 or set(y) != {0, 1}:
        raise ValueError("expected 3D features and binary labels")
    cv = StratifiedGroupKFold(5, shuffle=True, random_state=42)
    splits = list(cv.split(x, y, ids))
    auc = []
    for layer in x.transpose(1, 0, 2):
        folds = []
        for train, test in splits:
            lr = make_pipeline(
                StandardScaler(),
                LogisticRegression(
                    C=1, solver="liblinear", max_iter=1000, random_state=42
                ),
            )
            lr.fit(layer[train], y[train])
            folds.append(roc_auc_score(y[test], lr.decision_function(layer[test])))
        auc.append(np.mean(folds))
    return np.array(auc)
