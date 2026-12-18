"""Nested LOFO replay of regularized linear, quadratic and RBF classifiers."""

import json

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import PolynomialFeatures, StandardScaler
from sklearn.svm import SVC

from detector import FAMILIES, delta_eval as delta, det_eval as base, normalization as n

OUTPUT = delta.OUTPUT.with_name("nonlinear.json")
BLOCKS = {"D1": "signed_d2", "D2": "delta", "D1+D2": "signed_d2_delta"}
# The first candidate wins an exact tie. The fixed baseline is also in the linear grid.
GRID = {method: [{"alpha": a} for a in (1., 10., 0.1)]
        for method in ("linear", "squares", "interactions", "poly2")}
GRID["rbf"] = [{"C": c, "gamma_factor": g} for c in (1., 0.1, 10.) for g in (1., 0.25, 4.)]


def dataset():
    rows = n.dataset()
    prepared, _ = delta.prepare(rows, base.read(delta.INPUT))
    return [prepared[r["sha256"]] | {"variant": r["variant"]} for r in rows]


def labels(rows):
    return np.array([int(r["variant"] in n.bracket.TARGETS) for r in rows])


def scaled(train, test, block):
    x, keys = base.feature_matrix(train, BLOCKS[block])
    z, other = base.feature_matrix(test, BLOCKS[block])
    if keys != other:
        raise ValueError("feature mismatch")
    scaler = StandardScaler().fit(x)
    return scaler.transform(x), scaler.transform(z)


def expand(method, x, z):
    if method in ("linear", "rbf"):
        return x, z
    if method == "squares":
        return np.column_stack((x, x ** 2)), np.column_stack((z, z ** 2))
    poly = PolynomialFeatures(degree=2, interaction_only=method == "interactions", include_bias=False)
    return poly.fit_transform(x), poly.transform(z)


def predict(method, params, x, y, z):
    if method == "rbf":
        model = SVC(kernel="rbf", class_weight="balanced", C=params["C"],
                    gamma=params["gamma_factor"] / x.shape[1])
    else:
        model = LogisticRegression(alpha=params["alpha"], class_weight="balanced", solver="lbfgs",
                                   random_state=0, max_iter=2000)
    score = model.fit(x, y).decision_function(z)
    if not np.isfinite(score).all():
        raise ValueError("non-finite decision scores")
    return score


def auc(y, score):
    # Each family has six positives and sixteen negatives. Count ties as half a win.
    diff = score[y == 1, None] - score[y == 0]
    return (2 * np.count_nonzero(diff > 0) + np.count_nonzero(diff == 0)) / (2 * diff.size)


def select(train):
    """Select regularization and method using only the four outer training families."""
    families = sorted({r["family"] for r in train})
    if len(families) != 4:
        raise ValueError("expected four training families")
    pair_counts = []
    inner = {b: {m: [[] for _ in grid] for m, grid in GRID.items()} for b in BLOCKS}
    for family in families:
        tr = [r for r in train if r["family"] != family]
        val = [r for r in train if r["family"] == family]
        base.assert_disjoint("inner", tr, val)
        y, target = labels(tr), labels(val)
        pair_counts.append(int(2 * target.sum() * (len(target) - target.sum())))
        for block in BLOCKS:
            x, z = scaled(tr, val, block)
            for method, grid in GRID.items():
                a, b = expand(method, x, z)
                for i, params in enumerate(grid):
                    inner[block][method][i].append(auc(target, predict(method, params, a, y, b)))

    if len(set(pair_counts)) != 1:
        raise ValueError("expected equal class counts across inner folds")
    denominator = pair_counts[0]
    selected = {}
    for block, methods in inner.items():
        choices = {}
        for method, values in methods.items():
            # All inner families have the same denominator, so sum exact pair credits.
            means = [sum(round(denominator * v) for v in scores) / (denominator * len(scores)) for scores in values]
            i = int(np.argmax(means))
            choices[method] = {"block": block, "method": method,
                               "params": GRID[method][i], "inner_roc_auc": means[i]}
            if method == "linear":
                choices["fixed_lr"] = {"block": block, "method": method,
                                       "params": GRID[method][0], "inner_roc_auc": means[0]}
        choices["nested_pick"] = max((choices[m] for m in GRID), key=lambda v: v["inner_roc_auc"])
        selected[block] = choices
    selected["global"] = {"nested_pick": max(
        (selected[b]["nested_pick"] for b in BLOCKS), key=lambda v: v["inner_roc_auc"]
    )}
    return selected, inner


def fold(name, train, test):
    base.assert_disjoint(name, train, test)
    selected, inner = select(train)
    y = labels(train)
    scores = {}
    for block in BLOCKS:
        x, z = scaled(train, test, block)
        scores[block] = {}
        for key in ("fixed_lr", *GRID):
            spec = selected[block][key]
            method = spec["method"]
            a, b = expand(method, x, z)
            scores[block][key] = predict(method, spec["params"], a, y, b).tolist()
        scores[block]["nested_pick"] = scores[block][selected[block]["nested_pick"]["method"]]
    winner = selected["global"]["nested_pick"]
    scores["global"] = {"nested_pick": scores[winner["block"]][winner["method"]]}
    return {"family": name.split(":")[1], "test_sha256s": [r["sha256"] for r in test],
            "variants": [r["variant"] for r in test], "scores": scores,
            "inner_families": sorted({r["family"] for r in train}),
            "inner_roc_auc": inner, "selected": selected}


def metrics(fold_result):
    variants = np.array(fold_result["variants"])
    masks = {"overall": np.ones(len(variants), dtype=bool),
             "projections": ~np.isin(variants, ["O", "P"])}
    return {
        block: {key: {group: delta.metrics(variants[mask], np.asarray(score)[mask], 0.)
                      for group, mask in masks.items()} for key, score in methods.items()}
        for block, methods in fold_result["scores"].items()
    }


def evaluate():
    rows = dataset()
    folds = [fold(name, tr, te) for name, tr, te in base.folds(rows) if name.startswith("lofo:")]
    by_family = {f["family"]: metrics(f) for f in folds}
    macro = {}
    for block, methods in folds[0]["scores"].items():
        macro[block] = {}
        for method in methods:
            values = [by_family[f][block][method] for f in FAMILIES]
            macro[block][method] = delta.summarize([{"groups": v} for v in values])["groups"]
    return {
        "n": len(rows), "n_projections": 90, "blocks": BLOCKS, "grid": GRID,
        "protocol": {"outer": "5 LOFO", "inner": "4 LOFO, macro ROC-AUC",
                     "tie_break": "first grid candidate, then method order, then block order",
                     "gamma": "gamma_factor / input dimension", "threshold": 0,
                     "scaling": "StandardScaler on training rows before polynomial expansion",
                     "class_weight": "balanced"},
        "macro": macro, "by_family": by_family, "folds": folds,
    }


if __name__ == "__main__":
    OUTPUT.write_text(json.dumps(evaluate(), allow_nan=False, separators=(",", ":")) + "\n",
                      encoding="utf-8")
    print(OUTPUT)
