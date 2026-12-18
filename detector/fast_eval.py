"""CPU LR replay with nested family-disjoint threshold calibration."""

import argparse
import json
import math
from fractions import Fraction
from pathlib import Path

import numpy as np

from detector import FAMILIES, bracket_eval as bracket, det_eval as base
from detector import normalization as n, paired_features as paired

BASE = ("d1", "d2", "signed_d2", "symmetric_d2")
EXTRA = ("extra_d1", "combined_d1", "geom", "align", "extra_d2",
         "signed_d2_extra", "signed_d2_extra_delta")
COUNTS = ("tp", "fp", "tn", "fn", "fp_O", "fp_P", "fp_R")


def validate_extra(rows, extra):
    index = {r["sha256"]: r for r in rows}
    if len(extra) != len(index):
        raise ValueError(f"expected {len(index)} extra rows")
    seen = {}
    schema = None
    for row in extra:
        if not isinstance(row, dict) or set(row) != {"family", "variant", "series", "sha256", "d1", "d2"}:
            raise ValueError("unexpected extra schema")
        sha = row["sha256"]
        if not isinstance(sha, str) or sha not in index or sha in seen:
            raise ValueError("unknown or duplicate extra SHA")
        if type(row["series"]) is not int or any(
            row[k] != index[sha][k] for k in ("family", "variant", "series")
        ):
            raise ValueError(f"metadata mismatch for {sha}")
        vectors = {k: base.nums(row, k) for k in ("d1", "d2")}
        keys = tuple(sorted(v) for v in vectors.values())
        if schema is None:
            schema = keys
            for prefix in ("geom_", "align_"):
                if not any(k.startswith(prefix) for k in vectors["d2"]):
                    raise ValueError(f"missing {prefix} features")
        if keys != schema:
            raise ValueError("inconsistent extra columns")
        seen[sha] = vectors
    return seen


def prepare(rows, extra=None):
    prepared, _ = paired.prepare(rows)
    if extra is not None:
        data = validate_extra(rows, extra)
        refs = {r["family"]: data[r["sha256"]]["d1"] for r in rows if r["variant"] == "O"}
        for sha, row in prepared.items():
            a, b = data[sha]["d1"], data[sha]["d2"]
            ref = refs[row["family"]]
            delta = {"delta_" + k: v - ref[k] for k, v in a.items()}
            combined = row["signed_d2"] | {"extra_" + k: v for k, v in b.items()}
            row.update(
                extra_d1=a, combined_d1=row["d1"] | {"extra_" + k: v for k, v in a.items()},
                geom={k: v for k, v in b.items() if k.startswith("geom_")},
                align={k: v for k, v in b.items() if k.startswith("align_")},
                extra_d2=b, signed_d2_extra=combined, signed_d2_extra_delta=combined | delta,
            )
    first = next(iter(prepared.values()))
    columns = {k: sorted(first[k]) for k in (BASE if extra is None else BASE + EXTRA)}
    return prepared, columns


def best_threshold(groups):
    """Equal family BA, then closest to zero, then lower cut. Prediction uses >=."""
    scores = np.concatenate([score for _, score in groups])
    if not np.isfinite(scores).all():
        raise ValueError("non-finite inner scores")
    # Include the nearest representable cut above positive scores for open intervals.
    cuts = np.unique(np.r_[0., scores, np.nextafter(scores[scores >= 0], np.inf)])
    strata = [score[y == label] for y, score in groups for label in (False, True)]
    if any(not len(x) for x in strata):
        raise ValueError("inner family lacks a class")
    # Integer weights avoid floating-point tie breaks.
    scale = math.lcm(*(len(x) for x in strata))
    correct = np.zeros(len(cuts), dtype=np.int64)
    for i, x in enumerate(strata):
        below = np.searchsorted(np.sort(x), cuts)
        correct += (below if i % 2 == 0 else len(x) - below) * (scale // len(x))
    tied = cuts[correct == correct.max()]
    return float(tied[np.argmin(np.abs(tied))])


def inner_oof(train, block):
    groups = []
    for family in sorted({r["family"] for r in train}):
        inner = [r for r in train if r["family"] != family]
        held = [r for r in train if r["family"] == family]
        y = np.array([r["variant"] in bracket.TARGETS for r in held])
        groups.append((y, base.lr(inner, held, block)))
    return groups


def inner_auc(groups):
    # Twice the concordant-pair count gives exact half credit to tied scores.
    total = Fraction()
    for y, score in groups:
        diff = score[y, None] - score[~y]
        wins = 2 * np.count_nonzero(diff > 0) + np.count_nonzero(diff == 0)
        total += Fraction(wins, 2 * diff.size)
    return float(total / len(groups))


def fit_selection(train, columns):
    thresholds, auc = {}, {}
    for block in columns:
        groups = inner_oof(train, block)
        thresholds[block] = best_threshold(groups)
        auc[block] = inner_auc(groups)
    selected = min(columns, key=lambda k: (-auc[k], len(columns[k]), k))
    return thresholds, auc, selected


def metrics(variants, score, cut):
    y = np.isin(variants, bracket.TARGETS)
    random = np.isin(variants, list(bracket.CONTROLS))
    mask = y | random
    out = bracket.metrics(y, score, cut)
    sub = bracket.metrics(y[mask], score[mask], cut)
    for key in ("roc_auc", "balanced_accuracy", "ap"):
        out["projection_" + key] = sub[key]
    out["fp_R"] = sub["fp"]
    for variant in ("O", "P"):
        out["fp_" + variant] = int(np.count_nonzero(score[variants == variant] >= cut))
    return out


def fold(name, train, test, prepared, columns):
    base.assert_disjoint(name, train, test)
    tr = [prepared[r["sha256"]] for r in train]
    thresholds, auc, selected = fit_selection(tr, columns)
    te = [prepared[r["sha256"]] for r in test]
    variants = np.array([r["variant"] for r in test])
    parts = name.split(":")
    result = {
        "family": parts[1], "series": int(parts[2]) if len(parts) == 3 else None,
        "test_sha256s": [r["sha256"] for r in test], "scores": {}, "thresholds": {}, "metrics": {},
    }
    for block in columns:
        cut = thresholds[block]
        score = base.lr(tr, te, block)
        result["scores"][block] = score.tolist()
        result["thresholds"][block] = cut
        result["metrics"][block] = {
            "zero": metrics(variants, score, 0.),
            "calibrated": metrics(variants, score, cut),
        }
    if "extra_d1" in columns:
        result["selected"] = selected
        result["inner_roc_auc"] = auc
        for key in ("scores", "thresholds", "metrics"):
            result[key]["nested_pick"] = result[key][selected]
    return result


def summarize(folds):
    summary = {}
    for block in folds[0]["metrics"]:
        summary[block] = {}
        for mode in ("zero", "calibrated"):
            rows = [f["metrics"][block][mode] for f in folds]
            summary[block][mode] = {
                k: sum(r[k] for r in rows) if k in COUNTS else float(np.mean([r[k] for r in rows]))
                for k in rows[0]
            }
    return summary


def historical(rows, extra, real, prepared, columns, lofo):
    """Two dependent positive pairs. Reuse LOFO selection and cuts without fitting on them."""
    _, by_family = base.load_features(bracket.RESULTS / "detector.jsonl")
    checks = [r for family in by_family.values() for r in family]
    if len(checks) != 4:
        raise ValueError("missing historical A/S pairs")
    base.check_hashes(rows + checks)
    validate_extra(checks, real)
    # Only Original aggregates are required to construct the paired test features.
    originals = [r for r in rows if r["variant"] == "O"]
    extra_refs = [r for r in extra if r["variant"] == "O"]
    test_data, test_columns = prepare(originals + checks, extra_refs + real)
    if test_columns != columns:
        raise ValueError("historical feature mismatch")

    folds = {f["family"]: f for f in lofo}
    result = {}
    for family, test in by_family.items():
        train = [r for r in rows if r["family"] != family]
        base.assert_disjoint("historical:" + family, train, test)
        tr = [prepared[r["sha256"]] for r in train]
        te = [test_data[r["sha256"]] for r in test]
        ref = folds[family]
        scores = {block: base.lr(tr, te, block) for block in columns}
        scores["nested_pick"] = scores[ref["selected"]]
        result[family] = {}
        for i, row in enumerate(test):
            result[family][row["variant"]] = {
                block: {"score": float(values[i]), "zero": int(values[i] >= 0),
                        "calibrated": int(values[i] >= ref["thresholds"][block])}
                for block, values in scores.items()
            }
    return result


def evaluate(extra=None, real=None):
    if real is not None and extra is None:
        raise ValueError("--real requires --extra")
    rows = n.dataset()
    prepared, columns = prepare(rows, extra)
    splits = {"lofo": [], "strict": []}
    for name, train, test in base.folds(rows):
        split = name.split(":")[0]
        if split in splits:
            splits[split].append(fold(name, train, test, prepared, columns))
    report = {"n": len(rows), "n_projections": 90, "columns": columns}
    for split, folds in splits.items():
        report[split] = {
            "n_folds": len(folds), "macro": summarize(folds), "folds": folds,
            "by_family": {f: summarize([v for v in folds if v["family"] == f]) for f in FAMILIES},
        }
    if real is not None:
        report["real"] = historical(rows, extra, real, prepared, columns, splits["lofo"])
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--extra", type=Path)
    parser.add_argument("--real", type=Path, help="Two dependent historical A/S pairs (requires --extra)")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.real and not args.extra:
        parser.error("--real requires --extra")
    report = evaluate(base.read(args.extra) if args.extra else None,
                      base.read(args.real) if args.real else None)
    payload = json.dumps(report, allow_nan=False, separators=(",", ":"))
    if args.output:
        args.output.write_text(payload + "\n", encoding="utf-8")
    else:
        print(payload)


if __name__ == "__main__":
    main()
