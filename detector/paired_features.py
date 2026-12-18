"""CPU replay using the known family Original as a fixed D1 reference."""

import json

import numpy as np
from sklearn.preprocessing import StandardScaler

from detector import D1_KEYS, boosting, normalization as n

OUTPUT = n.bracket.RESULTS / "paired_features.json"
EPS = 1e-12


def transforms(edited, original):
    result = {"signed": {}, "relative": {}, "symmetric": {}}
    for key in D1_KEYS:
        x, ref = edited[key], original[key]
        delta = x - ref
        result["signed"][key] = delta
        result["relative"][key] = delta / max(abs(ref), EPS)
        result["symmetric"][key] = 2 * delta / (abs(x) + abs(ref) + EPS)
    return result


def blocks(row, original):
    out = {"d3": row["d3"]}
    for mode, values in transforms(row["d1"], original).items():
        paired = {"d1_" + k: v for k, v in values.items()}
        out[mode + "_only"] = paired
        out[mode + "_d2"] = paired | {"d2_" + k: v for k, v in row["d2"].items()}
        out[mode + "_zhao"] = paired | {"d2_zhao": row["d2"]["zhao"]}
        out[mode + "_append"] = row["d3"] | {"paired_" + k: v for k, v in values.items()}
    return out


def prepare(rows):
    # Strict series 1/2 also need the held-out family's O, solely as a reference.
    refs = {}
    for row in rows:
        if row["variant"] == "O":
            family = row["family"]
            if family in refs or row["series"] != -1:
                raise ValueError("invalid or duplicate Original")
            refs[family] = row["d1"]
    if set(refs) != set(n.FAMILIES):
        raise ValueError("missing family Original")
    prepared = {}
    columns = {}
    for row in n.with_d3(rows):
        features = blocks(row, refs[row["family"]])
        prepared[row["sha256"]] = row | features
        if not columns:
            columns = {k: sorted(v) for k, v in features.items()}
    return prepared, columns


def fold(name, train, test, prepared, columns):
    n.base.assert_disjoint(name, train, test)
    tr = [prepared[r["sha256"]] for r in train]
    te = [prepared[r["sha256"]] for r in test]
    variants = np.array([r["variant"] for r in test])
    y = np.array([n.base.LABEL[r["variant"]] for r in tr])
    result = {"lr": {}, "gb": {}}
    for key, expected in columns.items():
        result["lr"][key] = boosting.metrics(variants, n.base.lr(tr, te, key))
        x, keys = n.base.feature_matrix(tr, key)
        z, other = n.base.feature_matrix(te, key)
        if keys != expected or other != expected:
            raise ValueError(f"{key}: feature mismatch")
        scaler = StandardScaler().fit(x)
        scores = boosting.fit_predict(scaler.transform(x), y, scaler.transform(z))
        result["gb"][key] = boosting.metrics(variants, scores)
    return result


def summarize(folds):
    return {"n_folds": len(folds), **{
        model: boosting.summarize([f[model] for f in folds]) for model in ("lr", "gb")
    }}


def evaluate():
    rows = n.dataset()
    prepared, columns = prepare(rows)
    splits = {"lofo": [], "strict": []}
    for name, train, test in n.base.folds(rows):
        split = name.split(":")[0]
        if split in splits:
            splits[split].append(fold(name, train, test, prepared, columns))
    return {
        "n": len(rows), "n_projections": 90, "columns": columns, "eps": EPS,
        "reference": "Same-family Original D1 aggregates, required at inference",
        "params": boosting.PARAMS, "threshold": 0,
        **{key: summarize(folds) for key, folds in splits.items()},
    }


if __name__ == "__main__":
    OUTPUT.write_text(json.dumps(evaluate(), allow_nan=False, separators=(",", ":")) + "\n",
                      encoding="utf-8")
    print(OUTPUT)
