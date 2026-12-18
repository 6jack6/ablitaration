"""Compare fixed tree counts using one CPU fit per feature set and fold."""

import json

import numpy as np
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.metrics import average_precision_score
from sklearn.preprocessing import StandardScaler
from sklearn.utils.class_weight import compute_sample_weight

from detector import boosting, normalization as n, paired_features as paired

COUNTS = (5, 10, 20, 30, 40)
OUTPUT = n.bracket.RESULTS / "tree_counts.json"


def stages(x, y, z):
    model = GradientBoostingClassifier(**boosting.PARAMS)
    model.fit(x, y, sample_weight=compute_sample_weight("balanced", y))
    return {i: scores.reshape(len(z)).copy() for i, scores in enumerate(model.staged_decision_function(z), 1)
            if i in COUNTS}


def paired_inputs(train, test, prepared, columns):
    tr = [prepared[r["sha256"]] for r in train]
    te = [prepared[r["sha256"]] for r in test]
    for key, expected in columns.items():
        x, keys = n.base.feature_matrix(tr, key)
        z, other = n.base.feature_matrix(te, key)
        if keys != expected or other != expected:
            raise ValueError(f"{key}: feature mismatch")
        scaler = StandardScaler().fit(x)
        yield key, scaler.transform(x), scaler.transform(z)


def fold(name, train, test, prepared, columns):
    n.base.assert_disjoint(name, train, test)
    y = np.array([int(r["variant"] in n.bracket.TARGETS) for r in train])
    variants = np.array([r["variant"] for r in test])
    mask = ~np.isin(variants, ["O", "P"])
    targets = np.isin(variants[mask], n.bracket.TARGETS)
    out = {}
    for group, inputs in (("base", boosting.inputs(train, test)),
                          ("paired", paired_inputs(train, test, prepared, columns))):
        out[group] = {count: {} for count in COUNTS}
        for key, x, z in inputs:
            for count, scores in stages(x, y, z).items():
                metrics = boosting.metrics(variants, scores)
                metrics["projection_ap"] = float(average_precision_score(targets, scores[mask]))
                out[group][count][key] = metrics
    return out


def summarize(folds):
    report = {"n_folds": len(folds)}
    for group in ("base", "paired"):
        report[group] = {}
        for count in COUNTS:
            rows = [f[group][count] for f in folds]
            results = {}
            for key, metrics in boosting.summarize(rows).items():
                results[key] = {m: v["mean"] for m, v in metrics.items()}
                results[key]["projection_ap"] = float(np.mean([r[key]["projection_ap"] for r in rows]))
            report[group][str(count)] = results
    return report


def evaluate():
    rows = boosting.dataset()
    prepared, columns = paired.prepare(rows)
    splits = {"lofo": [], "strict": []}
    for name, train, test in n.base.folds(rows):
        split = name.split(":")[0]
        if split in splits:
            splits[split].append(fold(name, train, test, prepared, columns))
    return {
        "n": len(rows), "n_projections": 90, "counts": list(COUNTS), "threshold": 0,
        "fixed_params": {k: v for k, v in boosting.PARAMS.items() if k != "n_estimators"},
        **{split: summarize(folds) for split, folds in splits.items()},
    }


if __name__ == "__main__":
    OUTPUT.write_text(json.dumps(evaluate(), allow_nan=False, separators=(",", ":")) + "\n",
                      encoding="utf-8")
    print(OUTPUT)
