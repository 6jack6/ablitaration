"""Fixed CPU gradient boosting replay: python -m detector.boosting."""

import argparse
import json
from pathlib import Path

import numpy as np
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.utils.class_weight import compute_sample_weight

from detector import feature_ablation as ablation
from detector import normalization as n

OUTPUT = n.bracket.RESULTS / "boosting.json"
PARAMS = dict(n_estimators=40, learning_rate=0.05, max_depth=2, min_samples_leaf=5,
              subsample=1.0, random_state=42)
COUNTS = ("tp", "fp", "fp_O", "fp_P", "fp_R")
METRICS = ("roc_auc", "balanced_accuracy", "ap", "projection_roc_auc",
           "projection_balanced_accuracy", *COUNTS)


def dataset():
    # Keep original variants so n.metrics can identify the 90 projections.
    rows = n.dataset()
    return [
        row | ablation.blocks(features) for row, features in zip(rows, n.with_d3(rows))
    ]


def inputs(train, test):
    for block in ablation.blocks(train[0]):
        x, keys = n.base.feature_matrix(train, block)
        z, other = n.base.feature_matrix(test, block)
        if keys != other:
            raise ValueError("train/test feature mismatch")
        scaler = StandardScaler().fit(x)
        a, b = scaler.transform(x), scaler.transform(z)
        yield block, a, b
        if block in ("d1", "d2", "d3"):
            yield block + "_ln", n.layer_norm(x), n.layer_norm(z)
            yield block + "_standard_ln", n.layer_norm(a), n.layer_norm(b)


def fit_predict(x, y, z):
    model = GradientBoostingClassifier(**PARAMS)
    model.fit(x, y, sample_weight=compute_sample_weight("balanced", y))
    return model.decision_function(z)


def metrics(variants, scores):
    out = n.metrics(variants, scores)
    random = np.isin(variants, list(n.bracket.CONTROLS))
    out["projection_balanced_accuracy"] = float(
        (out["tp"] / (out["tp"] + out["fn"]) + 1 - out["fp_R"] / np.count_nonzero(random)) / 2
    )
    return out


def fold(name, train, test):
    n.base.assert_disjoint(name, train, test)
    y = np.array([int(r["variant"] in n.bracket.TARGETS) for r in train])
    variants = np.array([r["variant"] for r in test])
    return {key: metrics(variants, fit_predict(x, y, z)) for key, x, z in inputs(train, test)}


def summarize(folds):
    macro = {}
    for key in folds[0]:
        macro[key] = {}
        for metric in METRICS:
            values = [f[key][metric] for f in folds]
            value = sum(values) if metric in COUNTS else float(np.mean(values))
            # Retain the document schema for a single deterministic run.
            macro[key][metric] = {"mean": value, "std": 0.0, "values": [value]}
    return macro


def evaluate():
    rows = dataset()
    splits = {"lofo": [], "strict": []}
    for name, train, test in n.base.folds(rows):
        split = name.split(":")[0]
        if split in splits:
            splits[split].append(fold(name, train, test))
    return {
        "n": len(rows), "n_projections": 90, "params": PARAMS, "threshold": 0,
        **{key: {"n_folds": len(folds), "macro": summarize(folds)} for key, folds in splits.items()},
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    args = parser.parse_args()
    report = evaluate()
    args.output.write_text(
        json.dumps(report, allow_nan=False, separators=(",", ":")) + "\n",
        encoding="utf-8",
    )
    print(args.output)


if __name__ == "__main__":
    main()
