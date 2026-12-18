"""CPU replay for rank-1 controls below and above each target's edit norm."""

import argparse
import json
import os
from pathlib import Path

if __name__ == "__main__":
    os.environ.update(CUDA_VISIBLE_DEVICES="", OMP_NUM_THREADS="2", MKL_NUM_THREADS="2",
                      OPENBLAS_NUM_THREADS="2", NUMEXPR_NUM_THREADS="2")

import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score

from detector import FAMILIES, det_eval as base

RESULTS = base.ROOT / "results"
SIDES = ("low", "high")
TARGETS = ("A", "S")
CONTROLS = {f"R{v}_{side}" for v in TARGETS for side in SIDES}


def canonical(rows):
    """Only the original class names are accepted by det_eval."""
    return [dict(r, variant=r["variant"].split("_")[0]) for r in rows]


def validate(pilot, controls):
    for rows, size in ((pilot, 80), (controls, 60)):
        if len(rows) != size or any(
            not isinstance(r, dict) or r.get("family") not in FAMILIES for r in rows
        ):
            raise ValueError(f"expected {size} rows from known families")
    if any(r.get("variant") not in CONTROLS for r in controls):
        raise ValueError("unexpected bracket variant")
    for family in FAMILIES:
        old = base.validate([r for r in pilot if r["family"] == family], family)
        fixed = [r for r in old if r["variant"] not in ("RA", "RS")]
        new = [r for r in controls if r["family"] == family]
        # Reuse the complete schema and uniqueness checks for each side independently.
        for side in SIDES:
            subset = [r for r in new if r["variant"].endswith("_" + side)]
            base.validate(fixed + canonical(subset), family)
        norms = {(r["variant"], r["series"]): r["d2"]["norm"] for r in old + new}
        for v in TARGETS:
            for s in range(3):
                if not norms[f"R{v}_low", s] < norms[v, s] < norms[f"R{v}_high", s]:
                    raise ValueError(f"{family}/{v}/{s}: expected low < target < high")
    base.check_hashes(pilot + controls)


def scores(train, test):
    tr, te = canonical(train), canonical(test)
    for block in ("d1", "d2"):
        yield block + "_lr", base.lr(tr, te, block), 0.0

    def sparse(rows):
        return [dict(r, d1={"zero_frac": r["d1"]["zero_frac"]}) for r in rows]

    yield "d1_zero_frac_lr", base.lr(sparse(tr), sparse(te), "d1"), 0.0
    for key in ("norm", "zhao"):
        raw = np.array([r["d2"][key] for r in te])
        yield "d2_" + key, 1 - raw if key == "zhao" else raw, base.threshold(tr, te, key)


def metrics(y, score, cut):
    pred = score >= cut
    tp, fp = int(sum(pred & y)), int(sum(pred & ~y))
    fn, tn = int(sum(~pred & y)), int(sum(~pred & ~y))
    return {
        "tp": tp, "fp": fp, "tn": tn, "fn": fn,
        "prevalence": float(y.mean()),
        "roc_auc": float(roc_auc_score(y, score)),
        "ap": float(average_precision_score(y, score)),
        "balanced_accuracy": (tp / (tp + fn) + tn / (tn + fp)) / 2,
    }


def groups(test):
    variants = np.array([r["variant"] for r in test])
    yield "overall", np.ones(len(test), dtype=bool)
    yield "S_vs_P", np.isin(variants, ["S", "P"])
    for name, targets in (("A_S_vs_all_R", TARGETS), ("S_vs_RS", ("S",)), ("A_vs_RA", ("A",))):
        prefixes = {"R" + t for t in targets}
        projections = {v for v in variants if v.split("_")[0] in prefixes}
        yield name, np.isin(variants, [*targets, *projections])
        if len(projections) > len(targets):
            for side in ("old", *SIDES):
                suffix = "" if side == "old" else "_" + side
                subset = projections.intersection(p + suffix for p in prefixes)
                if subset:
                    yield name + "_" + side, np.isin(variants, [*targets, *subset])


def fold(name, train, test):
    base.assert_disjoint(name, train, test)
    parts = name.split(":")
    variants = np.array([r["variant"] for r in test])
    y = np.isin(variants, TARGETS)
    masks = dict(groups(test))
    result = {
        "family": parts[1], "series": int(parts[2]) if len(parts) == 3 else None,
        "train_n": len(train), "test_n": len(test),
        "train_sha256s": sorted(r["sha256"] for r in train),
        "test_sha256s": [r["sha256"] for r in test],
        "thresholds": {}, "scores": {}, "groups": {group: {} for group in masks},
        "fp_by_variant": {},
    }
    for method, score, cut in scores(train, test):
        result["thresholds"][method] = float(cut) if np.isfinite(cut) else str(cut)
        result["scores"][method] = score.tolist()
        result["fp_by_variant"][method] = {
            str(v): {"n": int(sum(variants == v)), "fp": int(sum(score[variants == v] >= cut))}
            for v in sorted(set(variants[~y]))
        }
        for group, mask in masks.items():
            result["groups"][group][method] = metrics(y[mask], score[mask], cut)
    return result


def aggregate(folds):
    macro = {}
    for name, methods in folds[0]["groups"].items():
        macro[name] = {}
        for method, fields in methods.items():
            rows = [f["groups"][name][method] for f in folds]
            out = {}
            for key in fields:
                values = [r[key] for r in rows]
                out[key] = sum(values) if key in ("tp", "fp", "tn", "fn") else float(np.mean(values))
            macro[name][method] = out
    by_variant = {}
    for method in macro["overall"]:
        totals = {}
        for f in folds:
            for variant, counts in f["fp_by_variant"][method].items():
                entry = totals.setdefault(variant, {"n": 0, "fp": 0})
                entry["n"] += counts["n"]
                entry["fp"] += counts["fp"]
        for entry in totals.values():
            entry["fpr"] = entry["fp"] / entry["n"]
        by_variant[method] = totals
    return {"macro": macro, "fp_by_variant": by_variant, "folds": folds}


def run(pool, evaluation):
    splits = {"lofo": [], "strict": []}
    training = {name: train for name, train, _ in base.folds(pool)}
    for name, _, test in base.folds(evaluation):
        split = name.split(":")[0]
        if split in splits:
            splits[split].append(fold(name, training[name], test))
    return {split: aggregate(folds) for split, folds in splits.items()}


def evaluate(pilot, controls):
    validate(pilot, controls)
    fixed = [r for r in pilot if r["variant"] not in ("RA", "RS")]
    new = fixed + controls
    datasets = {"old": pilot, "bracket": new, "expanded": pilot + controls}
    for side in SIDES:
        datasets[side] = fixed + [r for r in controls if r["variant"].endswith("_" + side)]
    return {
        "protocol": "rank-1-bracket-v2",
        "aggregation": "Equal fold means including prevalence. Counts summed. Scores follow test_sha256s.",
        "n_unique_sha256": len(pilot) + len(controls), "n_triplets": len(controls) // 2,
        **{name: run(rows, rows) for name, rows in datasets.items()},
        "frozen": run(pilot, new),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--features", type=Path, default=RESULTS / "detector.jsonl")
    parser.add_argument("--controls", type=Path, default=RESULTS / "bracket.jsonl")
    parser.add_argument("--output", type=Path, default=RESULTS / "bracket_summary.json")
    args = parser.parse_args()
    pilot, _ = base.load_features(args.features)
    report = evaluate(pilot, base.read(args.controls))
    args.output.write_text(json.dumps(report, sort_keys=True, allow_nan=False, indent=2) + "\n",
                           encoding="utf-8")


if __name__ == "__main__":
    main()
