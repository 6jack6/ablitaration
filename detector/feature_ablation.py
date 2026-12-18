"""CPU feature ablations on existing bracket aggregates, with train-only scaling."""

import json
import math

import numpy as np

from detector import normalization as n


def derived(d1, d2):
    """Row-local transforms. D2 uses separate medians, not per-matrix measurements."""
    rms = [d1[k] for k in ("rms_o", "rms_down", "rms_embed")]
    zero, norm, zhao = d1["zero_frac"], d2["norm"], d2["zhao"]
    if not all(math.isfinite(v) for v in (*rms, zero, norm, zhao)):
        raise ValueError("non-finite aggregate")
    if min(rms) <= 0 or not 0 <= zero <= 1 or norm < 0 or not 0 <= zhao <= 1:
        raise ValueError("invalid aggregate for feature transform")
    o, down, embed = map(math.log, rms)
    relative = {
        "log_o_down": o - down,
        "log_embed_relative": embed - (o + down) / 2,
        "sqrt_zero_frac": math.sqrt(zero),
    }
    proxies = {
        "explained_proxy": norm * math.sqrt(1 - zhao ** 2),
        "residual_proxy": norm * zhao,
    }
    return relative, proxies


def blocks(row):
    d1, d2, d3 = row["d1"], row["d2"], row["d3"]
    relative, proxies = derived(d1, d2)
    return {
        "d1": d1, "d2": d2, "d3": d3,
        "d3_without_zhao": {k: v for k, v in d3.items() if k != "d2_zhao"},
        "d3_without_norm": {k: v for k, v in d3.items() if k != "d2_norm"},
        "d2_norm_only": {"norm": d2["norm"]},
        "d2_zhao_only": {"zhao": d2["zhao"]},
        "d1_relative": d1 | relative,
        "d2_proxies": d2 | proxies,
        "d3_relative": d3 | relative,
        "d3_proxies": d3 | proxies,
        "d3_both": d3 | relative | proxies,
    }


def evaluate():
    rows = n.dataset()
    # Canonical names are for LR labels only. Keep the original variants for FP groups.
    prepared = {}
    for row in n.with_d3(rows):
        features = blocks(row)
        prepared[row["sha256"]] = row | features
    columns = {key: sorted(values) for key, values in blocks(prepared[rows[0]["sha256"]]).items()}
    splits = {"lofo": [], "strict": []}
    for name, train, test in n.base.folds(rows):
        split = name.split(":")[0]
        if split not in splits:
            continue
        n.base.assert_disjoint(name, train, test)
        tr = [prepared[r["sha256"]] for r in train]
        te = [prepared[r["sha256"]] for r in test]
        variants = np.array([r["variant"] for r in test])
        mask = ~np.isin(variants, ["O", "P"])
        overall, projections = {}, {}
        for key in columns:
            score = n.base.lr(tr, te, key)
            overall[key] = n.metrics(variants, score)
            projections[key] = n.metrics(variants[mask], score[mask])
        splits[split].append((overall, projections))

    report = {"n": len(rows), "columns": columns, "derived_from_aggregates": True}
    for split, folds in splits.items():
        report[split] = {
            "n_folds": len(folds),
            "macro": n.summarize([overall for overall, _ in folds]),
            "projections": n.summarize([subset for _, subset in folds]),
        }
    return report


if __name__ == "__main__":
    print(json.dumps(evaluate(), indent=2, allow_nan=False))
