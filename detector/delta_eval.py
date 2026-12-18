"""CPU replay of Hurtado E1 and delta features on the 110 bracket checkpoints."""

import argparse
import json
import math
from statistics import median
from pathlib import Path

import numpy as np

from detector import FAMILIES, bracket_eval as bracket, det_eval as base
from detector import normalization as n, paired_features as paired

INPUT = bracket.RESULTS / "delta.jsonl"
OUTPUT = bracket.RESULTS / "delta_summary.json"
E1 = ("e1", "e1_band_changed", "e1_all_changed", "e1_all_zero")
LR = ("signed_d2", "delta", "signed_d2_e1", "signed_d2_delta")
COUNTS = ("tp", "fp", "tn", "fn", "fp_O", "fp_P", "fp_R")
# Same float32 replay tolerances as delta_extract.assemble.
NORM_RTOL = 2e-6
NORM_ATOL = 2e-8


def number(x, unit=False):
    if type(x) not in (int, float) or not math.isfinite(x) or x < 0 or (unit and x > 1 + 1e-5):
        raise ValueError("invalid numeric layer statistic")
    return float(x)


def average(values):
    return math.fsum(values) / len(values) if values else 0.0


def features(layers, expected_norm):
    """Use natural layer order, excluding undefined cosines and unchanged entropy."""
    if not isinstance(layers, list) or not layers:
        raise ValueError("expected nonempty layer list")
    depth = len(layers)
    start, stop = 33 * depth // 100, 67 * depth // 100
    all_e, changed_e, band, band_changed = [], [], [], []
    norms, entropies, pairs, neighbors = [], [], [], []
    energy = [0., 0., 0.]
    previous = set()
    for i, layer in enumerate(layers):
        if not isinstance(layer, dict) or set(layer) != {"o", "down", "pair", "prev_o", "prev_down"}:
            raise ValueError(f"layer {i}: unexpected schema")
        current = set()
        for kind in ("o", "down"):
            triple = layer[kind]
            if not isinstance(triple, list) or len(triple) != 3:
                raise ValueError(f"layer {i}: expected [e,h,n]")
            e, h, norm = number(triple[0], True), number(triple[1], True), number(triple[2])
            if norm == 0 and (e or h):
                raise ValueError(f"layer {i}: unchanged matrix has nonzero statistics")
            all_e.append(e)
            if start <= i <= stop:
                band.append(e)
                if norm:
                    band_changed.append(e)
            if norm:
                current.add(kind)
                changed_e.append(e)
                entropies.append(h)
                norms.append(norm)
                energy[3 * i // depth] += norm ** 2
            prev = number(layer["prev_" + kind], True)
            if kind in current and kind in previous:
                neighbors.append(prev)
            elif prev:
                raise ValueError(f"layer {i}: invalid previous cosine")
        pair = number(layer["pair"], True)
        if len(current) == 2:
            pairs.append(pair)
        elif pair:
            raise ValueError(f"layer {i}: invalid pair cosine")
        previous = current

    observed = median(norms) if norms else 0.
    if bool(norms) != bool(expected_norm) or not math.isclose(
        observed, expected_norm, rel_tol=NORM_RTOL, abs_tol=NORM_ATOL
    ):
        raise ValueError(f"d2.norm mismatch: {observed} vs {expected_norm}")
    raw = {"e1": average(band), "e1_band_changed": average(band_changed),
           "e1_all_changed": average(changed_e), "e1_all_zero": average(all_e)}
    total = sum(energy)
    delta = {"e1": raw["e1"], "h": average(entropies), "pair": average(pairs),
             "prev": average(neighbors)}
    delta.update({f"energy_{j}": v / total if total else 0. for j, v in enumerate(energy)})
    return raw, delta


def prepare(rows, records):
    base.check_hashes(rows)
    expected = {r["sha256"]: r for r in rows}
    if len(records) != len(expected):
        raise ValueError(f"expected {len(expected)} delta records")
    prepared, _ = paired.prepare(rows)
    seen, depths = set(), {}
    for record in records:
        if not isinstance(record, dict) or set(record) != {"family", "variant", "series", "sha256", "layers"}:
            raise ValueError("invalid delta record schema")
        sha = record["sha256"]
        if not isinstance(sha, str) or sha not in expected or sha in seen:
            raise ValueError("unknown or duplicate SHA")
        seen.add(sha)
        row = expected[sha]
        if type(record["series"]) is not int or any(
            record[k] != row[k] for k in ("family", "variant", "series")
        ):
            raise ValueError(f"metadata mismatch for {sha}")
        layers = record["layers"]
        try:
            raw, delta = features(layers, row["d2"]["norm"])
        except ValueError as exc:
            raise ValueError(f"{row['family']}/{row['variant']}/{row['series']}: {exc}") from exc
        if depths.setdefault(row["family"], len(layers)) != len(layers):
            raise ValueError("inconsistent depth within family")
        item = prepared[sha]
        signed = item["signed_d2"]
        item.update(raw=raw, delta=delta, signed_d2_e1=signed | {"e1": raw["e1"]},
                    signed_d2_delta=signed | delta)
    return prepared, depths


def youden(y, score):
    """Maximize train BA for score >= cut. Break ties toward the highest cut.

    Use the next representable value above the train maximum for the all-negative rule.
    """
    pos, neg = int(y.sum()), int((~y).sum())
    if not pos or not neg:
        raise ValueError("training fold lacks a class")
    cuts = np.r_[np.unique(score), np.nextafter(score.max(), np.inf)]
    pred = score[:, None] >= cuts
    # Exact integer comparison of Youden indices with common denominators.
    objective = pred[y].sum(axis=0) * neg - pred[~y].sum(axis=0) * pos
    return float(cuts[objective == objective.max()][-1])


def masks(variants):
    yield "overall", np.ones(len(variants), dtype=bool)
    yield "projections", ~np.isin(variants, ["O", "P"])
    yield "A_vs_RA", np.isin(variants, ["A", "RA_low", "RA_high"])
    yield "S_vs_RS", np.isin(variants, ["S", "RS_low", "RS_high"])
    yield "A_S_vs_OP", np.isin(variants, ["A", "S", "O", "P"])


def metrics(variants, score, cut):
    y = np.isin(variants, bracket.TARGETS)
    result = bracket.metrics(y, score, cut)
    for v in ("O", "P"):
        result["fp_" + v] = int(np.count_nonzero(score[variants == v] >= cut))
    result["fp_R"] = result["fp"] - result["fp_O"] - result["fp_P"]
    return result


def fold(name, train, test, prepared):
    base.assert_disjoint(name, train, test)
    tr = [prepared[r["sha256"]] for r in train]
    te = [prepared[r["sha256"]] for r in test]
    variants = np.array([r["variant"] for r in test])
    y = np.array([r["variant"] in bracket.TARGETS for r in train])
    groups = dict(masks(variants))
    result = {group: {} for group in groups}
    cuts = {}
    for key in E1 + LR:
        if key in E1:
            cut = youden(y, np.array([r["raw"][key] for r in tr]))
            score = np.array([r["raw"][key] for r in te])
        else:
            cut = 0.
            score = base.lr(tr, te, key)
        cuts[key] = cut
        for group, mask in groups.items():
            result[group][key] = metrics(variants[mask], score[mask], cut)
    return result, cuts


def summarize(folds):
    output = {}
    for group, methods in folds[0].items():
        output[group] = {}
        for method, metrics_row in methods.items():
            values = [f[group][method] for f in folds]
            output[group][method] = {
                key: sum(v[key] for v in values) if key in COUNTS else float(np.mean([v[key] for v in values]))
                for key in metrics_row
            }
    return output


def distribution(rows, prepared):
    result = {}
    variants = {r["variant"] for r in rows}
    groups = {v: {v} for v in sorted(variants)}
    groups.update(RA={"RA_low", "RA_high"}, RS={"RS_low", "RS_high"},
                  R=bracket.CONTROLS, AS=set(bracket.TARGETS), OP={"O", "P"})
    for name, allowed in groups.items():
        scores = [prepared[r["sha256"]]["raw"]["e1"] for r in rows if r["variant"] in allowed]
        result[name] = {"n": len(scores), "min": min(scores), "median": median(scores), "max": max(scores)}
    return result


def evaluate(records):
    rows = n.dataset()
    prepared, depths = prepare(rows, records)
    splits = {s: {} for s in ("lofo", "strict")}
    for name, train, test in base.folds(rows):
        split = name.split(":")[0]
        if split in splits:
            splits[split][name] = fold(name, train, test, prepared)
    first = next(iter(prepared.values()))
    report = {
        "n": len(rows), "depths": depths, "e1_groups": distribution(rows, prepared),
        "columns": {k: sorted(first[k]) for k in LR},
        "protocol": {
            "band": "zero-based floor(.33L) through floor(.67L), inclusive",
            "e1": "band, zero fill, two matrices per layer, no inversion",
            "threshold": "score >= cut, max train Youden, highest cut on ties, LR cut 0",
            "energy": "fractions of total squared relative norms, third=floor(3i/L)",
            "norm_rtol": NORM_RTOL, "norm_atol": NORM_ATOL,
        },
    }
    for split, folds in splits.items():
        report[split] = {
            "n_folds": len(folds), "macro": summarize([m for m, _ in folds.values()]),
            "by_family": {f: summarize([m for name, (m, _) in folds.items() if name.split(":")[1] == f])
                          for f in FAMILIES},
            "thresholds": {name: cuts for name, (_, cuts) in folds.items()},
        }
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=INPUT)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    args = parser.parse_args()
    report = evaluate(base.read(args.input))
    args.output.write_text(json.dumps(report, allow_nan=False, separators=(",", ":")) + "\n",
                           encoding="utf-8")
    print(args.output)


if __name__ == "__main__":
    main()
