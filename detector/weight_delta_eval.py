"""Compare signed feature differences with features of the weight difference."""

import argparse
import json
from pathlib import Path

import numpy as np
from sklearn.preprocessing import StandardScaler

from detector import D1_KEYS, FAMILIES
from detector import det_eval as base
from detector import nonlinear as nl

INPUT = nl.OUTPUT.with_name("weight_delta.jsonl")
OUTPUT = nl.OUTPUT.with_name("weight_delta_summary.json")
GRID = nl.GRID["linear"]
METHODS = ("fixed_lr", "linear")
SCHEMA = {"family", "variant", "series", "sha256", "all", "changed"}


def blocks(row, record):
    signed = row["signed_d2"]
    original = {"d1_" + key: signed["d1_" + key] for key in D1_KEYS}
    norm_zhao = {k: signed[k] for k in ("d2_norm", "d2_zhao")}
    features = {"signed8": original, "D1": signed}
    for mode in ("all", "changed"):
        values = base.nums(record, mode)
        if set(values) != set(D1_KEYS):
            raise ValueError(f"unexpected {mode} feature schema")
        new = {"weight_delta_" + key: values[key] for key in D1_KEYS}
        features[mode + "8"] = new
        features["D1_" + mode] = new | norm_zhao
        features["D1_append_" + mode] = signed | new
    for name, values in list(features.items()):
        if name.startswith("D1"):
            features[name + "+D2"] = values | row["delta"]
    return features


def prepare(rows, records):
    base.check_hashes(rows)
    if len(rows) != 110 or len(records) != len(rows):
        raise ValueError("expected 110 weight delta records")
    lookup = {}
    for record in records:
        if not isinstance(record, dict) or set(record) != SCHEMA:
            raise ValueError("unexpected weight delta schema")
        sha = record["sha256"]
        if not isinstance(sha, str) or sha in lookup:
            raise ValueError("invalid or duplicate SHA")
        lookup[sha] = record
    prepared = []
    for row in rows:
        sha = row["sha256"]
        if sha not in lookup:
            raise ValueError(f"missing weight delta SHA {sha}")
        record = lookup[sha]
        if type(record["series"]) is not int or any(
            record[k] != row[k] for k in ("family", "variant", "series")
        ):
            raise ValueError(f"metadata mismatch for {sha}")
        features = blocks(row, record)
        prepared.append(row | features)
    columns = {key: sorted(v) for key, v in features.items()}
    return prepared, columns


def scaled(train, test, block):
    x, keys = base.feature_matrix(train, block)
    z, other = base.feature_matrix(test, block)
    if keys != other:
        raise ValueError(f"{block}: feature mismatch")
    scaler = StandardScaler().fit(x)
    return scaler.transform(x), scaler.transform(z)


def select(train, columns):
    families = sorted({r["family"] for r in train})
    if len(families) != 4:
        raise ValueError("expected four inner LOFO folds")
    inner = {block: {"linear": [[] for _ in GRID]} for block in columns}
    for family in families:
        tr = [r for r in train if r["family"] != family]
        val = [r for r in train if r["family"] == family]
        base.assert_disjoint("inner", tr, val)
        y, target = nl.labels(tr), nl.labels(val)
        if (len(target), target.sum()) != (22, 6):
            raise ValueError("unexpected inner family composition")
        for block in columns:
            x, z = scaled(tr, val, block)
            for i, params in enumerate(GRID):
                score = nl.predict("linear", params, x, y, z)
                inner[block]["linear"][i].append(nl.auc(target, score))

    selected = {}
    # Match nonlinear.select exactly: compare integer pair credits, first alpha wins ties.
    denominator = 2 * 6 * 16
    for block, table in inner.items():
        means = [
            sum(round(denominator * v) for v in scores) / (denominator * len(scores))
            for scores in table["linear"]
        ]
        selected[block] = {
            method: {
                "block": block,
                "method": "linear",
                "params": GRID[i],
                "inner_roc_auc": means[i],
            }
            for method, i in (("fixed_lr", 0), ("linear", int(np.argmax(means))))
        }
    return selected, inner


def fold(name, train, test, columns):
    base.assert_disjoint(name, train, test)
    selected, inner = select(train, columns)
    winner = max(
        (v["linear"] for v in selected.values()), key=lambda v: v["inner_roc_auc"]
    )
    y = nl.labels(train)
    scores = {}
    for block in columns:
        x, z = scaled(train, test, block)
        scores[block] = {
            method: nl.predict(
                "linear", selected[block][method]["params"], x, y, z
            ).tolist()
            for method in METHODS
        }
    return {
        "family": name.split(":")[1],
        "test_sha256s": [r["sha256"] for r in test],
        "variants": [r["variant"] for r in test],
        "scores": scores,
        "inner_families": sorted({r["family"] for r in train}),
        "inner_roc_auc": inner,
        "selected": selected,
        "nested_choice": winner,
    }


def nested_summary(folds, by_family):
    """Reuse predictions of each inner winner without accessing outer labels for selection."""
    selected = {f["family"]: f["nested_choice"] for f in folds}
    scores = {
        f["family"]: f["scores"][f["nested_choice"]["block"]]["linear"] for f in folds
    }
    metrics = {
        family: by_family[family][choice["block"]]["linear"]
        for family, choice in selected.items()
    }
    macro = nl.delta.summarize([{"groups": m} for m in metrics.values()])["groups"]
    return {
        "macro": macro,
        "by_family": metrics,
        "selected": selected,
        "scores": scores,
    }


def evaluate(records):
    rows, columns = prepare(nl.dataset(), records)
    folds = [
        fold(name, tr, te, columns)
        for name, tr, te in base.folds(rows)
        if name.startswith("lofo:")
    ]
    by_family = {f["family"]: nl.metrics(f) for f in folds}
    macro = {
        block: nl.delta.summarize([by_family[family][block] for family in FAMILIES])
        for block in columns
    }
    return {
        "n": len(rows),
        "n_projections": 90,
        "columns": columns,
        "grid": {"linear": GRID},
        "protocol": {
            "outer": "5 LOFO",
            "inner": "4 LOFO, macro ROC-AUC",
            "fixed_alpha": 1.0,
            "tie_break": "first alpha, then first block in columns",
            "threshold": 0,
            "scaling": "StandardScaler on training rows",
            "class_weight": "balanced",
        },
        "macro": macro,
        "by_family": by_family,
        "folds": folds,
        "nested": nested_summary(folds, by_family),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=INPUT)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    args = parser.parse_args()
    report = evaluate(base.read(args.input))
    args.output.write_text(
        json.dumps(report, allow_nan=False, separators=(",", ":")) + "\n",
        encoding="utf-8",
    )
    print(args.output)


if __name__ == "__main__":
    main()
