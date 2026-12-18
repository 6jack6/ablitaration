"""CPU comparison of feature scaling on the 110-checkpoint bracket pilot."""

import json

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

from detector import FAMILIES, bracket_eval as bracket, det_eval as base

EPS = 1e-5


def layer_norm(x):
    """Per checkpoint, population variance, no affine parameters."""
    centered = x - x.mean(axis=1, keepdims=True)
    return centered / np.sqrt(np.mean(centered ** 2, axis=1, keepdims=True) + EPS)


def dataset():
    pilot, _ = base.load_features(bracket.RESULTS / "detector.jsonl")
    controls = base.read(bracket.RESULTS / "bracket.jsonl")
    bracket.validate(pilot, controls)
    return [r for r in pilot if r["variant"] not in ("RA", "RS")] + controls


def scores(name, train, test):
    base.assert_disjoint(name, train, test)
    tr, te = bracket.canonical(train), bracket.canonical(test)
    y = np.array([base.LABEL[r["variant"]] for r in tr])
    for block in ("d1", "d2"):
        yield block + "_standard", base.lr(tr, te, block)
        x, keys = base.feature_matrix(tr, block)
        z, test_keys = base.feature_matrix(te, block)
        if keys != test_keys:
            raise ValueError("train/test feature mismatch")
        scaler = StandardScaler().fit(x)
        for suffix, a, b in (("_ln", x, z), ("_standard_ln", scaler.transform(x), scaler.transform(z))):
            model = LogisticRegression(alpha=1.0, class_weight="balanced", solver="lbfgs",
                                       random_state=0, max_iter=2000)
            model.fit(layer_norm(a), y)
            yield block + suffix, model.decision_function(layer_norm(b))


def summarize(folds):
    result = {}
    for key in folds[0]:
        rows = [f[key] for f in folds]
        result[key] = {
            metric: float(np.mean([r[metric] for r in rows]))
            for metric in ("roc_auc", "balanced_accuracy")
        }
        for count in ("tp", "fp", "tn", "fn"):
            result[key][count] = sum(r[count] for r in rows)
    return result


def evaluate():
    splits = {s: {f: [] for f in FAMILIES} for s in ("lofo", "strict")}
    for name, train, test in base.folds(dataset()):
        split, family, *_ = name.split(":")
        if split in splits:
            y = np.array([r["variant"] in bracket.TARGETS for r in test])
            splits[split][family].append({
                key: bracket.metrics(y, score, 0.0) for key, score in scores(name, train, test)
            })
    report = {"eps": EPS, "n": 110}
    for split, families in splits.items():
        folds = [fold for group in families.values() for fold in group]
        report[split] = {
            "n_folds": len(folds), "macro": summarize(folds),
            "by_family": {f: summarize(group) for f, group in families.items()},
        }
    return report


if __name__ == "__main__":
    print(json.dumps(evaluate(), indent=2, allow_nan=False))
