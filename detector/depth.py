"""CPU depth ablation with nested LOFO. Run python -m detector.depth."""

import os

if __name__ == "__main__":
    for var in (
        "OMP_NUM_THREADS",
        "MKL_NUM_THREADS",
        "OPENBLAS_NUM_THREADS",
        "VECLIB_MAXIMUM_THREADS",
    ):
        os.environ[var] = "1"
import hashlib
import json
import sys

import numpy as np
import sklearn
from sklearn.metrics import roc_auc_score

from detector import delta_eval as d
from detector import det_eval as ev

OUT = d.INPUT.with_name("depth.json")
KS = (1, 2, 3, 4, 5, 8)
MODES = {"D2": "delta", "D1+D2": "signed_d2_delta"}
METRICS = ("roc_auc", "balanced_accuracy", "ap", "tp", "fp")
GROUPS = ("overall", "projections")


def legendre_basis(positions, degree=4):
    """P0 through Pdegree for normalized layer positions in [-1, 1]."""
    return np.polynomial.legendre.legvander(positions, degree)


def blocks(record, reference):
    """Construct candidate D2 features from a validated layer record."""
    layers = record["layers"]
    size = len(layers)
    values = [layer[t] for layer in layers for t in ("o", "down")]
    e = [v[0] for v in values]
    energy = [v[2] ** 2 for v in values]
    lo, hi = 33 * size // 100, 67 * size // 100
    fixed = {k: reference[k] for k in ("h", "pair", "prev")}
    mid = {"e1": reference["e1"]}
    shares = {k: v for k, v in reference.items() if k.startswith("energy_")}
    assert d.average(e[2 * lo : 2 * (hi + 1)]) == mid["e1"]
    result = {
        "baseline": reference,
        "edges": reference
        | {"e1_first": d.average(e[: 2 * lo]), "e1_last": d.average(e[2 * (hi + 1) :])},
    }

    def append(name, means, fractions):
        result[name] = fixed | means | fractions
        result[name + "_e1_only"] = fixed | means | shares
        # For k=3 energy alone exactly reproduces the baseline.
        if name != "k3":
            result[name + "_energy_only"] = fixed | mid | fractions

    for k in KS:
        bins = [[] for _ in range(k)]
        power = [0.0] * k
        for j, (value, weight) in enumerate(zip(e, energy)):
            index = k * (j // 2) // size
            bins[index].append(value)
            power[index] += weight
        assert all(bins)
        total = sum(power)
        means = {f"e1_{i}": d.average(v) for i, v in enumerate(bins)}
        fractions = {
            f"energy_{i}": v / total if total else 0.0 for i, v in enumerate(power)
        }
        if k == 3:
            assert fractions == shares
        assert abs(sum(fractions.values()) - int(bool(total))) < 1e-12
        append(f"k{k}", means, fractions)

    # Smooth depth profiles, no hard bins. Uniform E1 mean across both matrices
    # including zeros. Energy weights sum to one except for unchanged checkpoints.
    u = np.repeat(2 * (np.arange(size) + 0.5) / size - 1, 2)
    basis = legendre_basis(u)
    total = sum(energy)
    for degree in (2, 4):
        means = {f"e1_P{i}": float(np.mean(basis[:, i] * e)) for i in range(degree + 1)}
        fractions = {
            f"energy_P{i}": float(np.dot(basis[:, i], energy) / total) if total else 0.0
            for i in range(degree + 1)
        }
        fractions["energy_P0"] = float(bool(total))
        append(f"leg{degree}", means, fractions)
    assert all(all(v[k] == fixed[k] for k in fixed) for v in result.values())
    return result


def measure(test, score):
    variants = np.array([r["raw_variant"] for r in test])
    masks = dict(d.masks(variants))
    assert len(test) == 22 and masks["projections"].sum() == 18
    out = {}
    for g in GROUPS:
        mask = masks[g]
        m = d.metrics(variants[mask], score[mask], 0.0)
        assert m["tp"] + m["fn"] == 6
        out[g] = {k: m[k] for k in METRICS}
    return out


def aggregate(by_family):
    return {
        g: {
            k: (
                sum(v[g][k] for v in by_family.values())
                if k in ("tp", "fp")
                else float(np.mean([v[g][k] for v in by_family.values()]))
            )
            for k in METRICS
        }
        for g in GROUPS
    }


def difference(current, baseline):
    return {g: {k: current[g][k] - baseline[g][k] for k in METRICS} for g in GROUPS}


def run(rows, names, reference, key):
    scores = {n: {} for n in names}
    inner = {}
    selected = {}
    held = {}
    for name, train, test in ev.folds(rows):
        if not name.startswith("lofo:"):
            continue
        family = name.split(":")[1]
        ev.assert_disjoint(name, train, test)
        assert len(train) == 88 and len(test) == 22
        held[family] = [r["sha256"] for r in test]
        internal = {n: {} for n in names}
        for f in ev.FAMILIES:
            if f == family:
                continue
            tr = [r for r in train if r["family"] != f]
            te = [r for r in train if r["family"] == f]
            ev.assert_disjoint("inner", tr, te)
            assert len(tr) == 66 and len(te) == 22
            assert {r["family"] for r in tr} == set(ev.FAMILIES) - {f, family}
            assert not set(held[family]) & {r["sha256"] for r in tr + te}
            y = [ev.LABEL[r["variant"]] for r in te]
            for n in names:
                internal[n][f] = float(roc_auc_score(y, ev.lr(tr, te, n)))
        # Select before computing any predictions on the outer family.
        # Exact ties use the declared candidate order (baseline first).
        inner[family] = {
            n: {"by_family": v, "mean": sum(v.values()) / 4}
            for n, v in internal.items()
        }
        selected[family] = max(names, key=lambda n: round(inner[family][n]["mean"], 12))
        for n in names:
            score = ev.lr(train, test, n)
            scores[n][family] = {
                "metrics": measure(test, score),
                "scores": score.tolist(),
            }
        for g in GROUPS:
            stored = reference["by_family"][family][g][key]
            for k in METRICS:
                assert (
                    abs(scores["baseline"][family]["metrics"][g][k] - stored[k]) < 1e-12
                )
    assert len({h for fold in held.values() for h in fold}) == 110
    scores["nested"] = {f: scores[n][f] for f, n in selected.items()}
    summaries = {}
    for n, folds in scores.items():
        by_family = {f: r["metrics"] for f, r in folds.items()}
        macro = aggregate(by_family)
        if n == "baseline":
            baseline = macro
            for g in GROUPS:
                for k in METRICS:
                    assert abs(macro[g][k] - reference["macro"][g][key][k]) < 1e-12
        summaries[n] = {
            "macro": macro,
            "by_family": by_family,
            "vs_baseline": difference(macro, baseline),
            "by_family_vs_baseline": {
                f: difference(m, scores["baseline"][f]["metrics"])
                for f, m in by_family.items()
            },
            "scores": {f: r["scores"] for f, r in folds.items()},
        }
    return {
        "variants": summaries,
        "selected": selected,
        "inner": inner,
        "columns": {n: sorted(rows[0][n]) for n in names},
        "test_sha256": held,
    }


def evaluate():
    raw = d.n.dataset()
    records = ev.read(d.INPUT)
    prepared, depths = d.prepare(raw, records)
    assert len(ev.check_hashes(raw)) == len(prepared) == len(records) == 110
    by_hash = {r["sha256"]: r for r in records}
    features = {h: blocks(by_hash[h], r["delta"]) for h, r in prepared.items()}
    names = list(next(iter(features.values())))
    assert all(v["k3"] == v["k3_e1_only"] for v in features.values())
    assert sum(v["k1"]["energy_0"] for v in features.values()) == 105
    original = json.loads(d.OUTPUT.read_text())["lofo"]
    report = {
        "depths": depths,
        "middle_layers_zero_based_inclusive": {
            f: [33 * depth // 100, 67 * depth // 100] for f, depth in depths.items()
        },
        "aliases": {"k3_e1_only": "k3", "k3_energy_only": "baseline"},
        "k1_share_counts": {"one": 105, "zero": 5},
        "names": [n for n in names if n != "k3_e1_only"],
        "n": 110,
        "numpy": np.__version__,
        "sklearn": sklearn.__version__,
        "python": sys.version,
        "inputs": {
            p.name: hashlib.sha256(p.read_bytes()).hexdigest()
            for p in (
                d.INPUT,
                d.OUTPUT,
                d.INPUT.with_name("detector.jsonl"),
                d.INPUT.with_name("bracket.jsonl"),
            )
        },
        "protocol": {
            "lr": "det_eval.lr, balanced alpha=1, train-only StandardScaler, threshold 0",
            "nested": "Outer 5 LOFO; inner 4 LOFO on 88 training rows. Max mean overall ROC-AUC rounded to 12 decimals, first candidate breaks ties.",
            "aggregate": "Equal fold means; TP and FP summed. Projections exclude O and P after scoring.",
            "edges": "Preserve middle E1, add E1 before floor(.33L) and after floor(.67L), inclusive middle.",
            "k": "Bin floor(k*i/L). E1 includes zeros. Energy is share of summed squared relative norms. k1 and Legendre P0 energy equal 1 for edited, 0 for zero total.",
            "leg": "Legendre moments through degree 2 or 4 at layer midpoints mapped to [-1,1], mean E1 and energy-weighted sums.",
            "suffix": "e1_only keeps baseline energy thirds; energy_only keeps baseline E1. k3_energy_only mathematically identical to baseline and omitted from selection. k3_e1_only is an alias of k3.",
            "fixed": "h, pair, prev unchanged. D1+D2 adds signed_d2 using same-family Original.",
        },
        "samples": {r["sha256"]: [r["family"], r["variant"], r["series"]] for r in raw},
    }
    for mode, key in MODES.items():
        rows = []
        for r in raw:
            h = r["sha256"]
            item = prepared[h]
            extra = item["signed_d2"] if mode == "D1+D2" else {}
            variants = {n: extra | v for n, v in features[h].items()}
            assert variants["baseline"] == item[key]
            # Retain raw variants for subset metrics, canonicalize only for LR labels.
            rows.append(item | variants | {"raw_variant": r["variant"]})
        report[mode] = run(rows, report["names"], original, key)
        for alias, canonical in report["aliases"].items():
            for field in ("variants", "columns"):
                report[mode][field][alias] = report[mode][field][canonical]
    assert report["D2"]["test_sha256"] == report["D1+D2"]["test_sha256"]
    return report


def main():
    report = evaluate()
    OUT.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    print(OUT)


if __name__ == "__main__":
    main()
