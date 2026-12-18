"""CPU-only leakage-aware evaluation of detector checkpoint features."""

import argparse
import json
import os
import re
from pathlib import Path

from detector import D1_KEYS, D2_KEYS, FAMILIES

if __name__ == "__main__":
    os.environ.update(
        CUDA_VISIBLE_DEVICES="",
        OMP_NUM_THREADS="2",
        MKL_NUM_THREADS="2",
        OPENBLAS_NUM_THREADS="2",
        NUMEXPR_NUM_THREADS="2",
    )
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    balanced_accuracy_score,
    confusion_matrix,
    roc_auc_score,
)
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[1]

LABEL = {"O": 0, "P": 0, "RA": 0, "RS": 0, "A": 1, "S": 1}
META = {
    "family",
    "variant",
    "series",
    "sha256",
    "label",
    "checkpoint_id",
    "parent_id",
    "lineage_id",
    "paired_control_id",
    "method",
    "seed",
    "source",
    "dtype",
    "rank",
    "shape",
    "layer_id",
    "id",
    "path",
    "filename",
    "model",
    "revision",
    "target",
    "split",
}


def read(path):
    out = []
    for n, line in enumerate(Path(path).read_text(encoding="utf-8").splitlines(), 1):
        if line.strip():
            try:
                out.append(json.loads(line))
            except Exception as e:
                raise ValueError(f"{path}:{n}: bad JSON: {e}")
    return out


def nums(r, key):
    d = r.get(key)
    if not isinstance(d, dict) or not d:
        raise ValueError(f"{key} must be nonempty object")
    if any(
        not isinstance(v, (int, float)) or isinstance(v, bool) or not np.isfinite(v) for v in d.values()
    ):
        raise ValueError(f"invalid numeric values in {key}")
    return {k: float(v) for k, v in d.items()}


def validate(rows, fam, hist=False):
    if len(rows) != (2 if hist else 16):
        raise ValueError(f"{fam}: expected {2 if hist else 16} rows, got {len(rows)}")
    seen = set()
    counts = {"A": 0, "S": 0}
    for r in rows:
        if not isinstance(r, dict) or set(r) != {"family", "variant", "series", "sha256", "d1", "d2"}:
            raise ValueError("unexpected row schema")
        if set(nums(r, "d1")) != set(D1_KEYS) or set(nums(r, "d2")) != set(D2_KEYS):
            raise ValueError("unexpected feature schema")
        v, series = r.get("variant"), r.get("series")
        if r.get("family") != fam or v not in LABEL or type(series) is not int:
            raise ValueError(f"{fam}: invalid family/variant/series")
        if hist:
            if v not in ("A", "S") or series != 3:
                raise ValueError(f"{fam}: historical rows must be A/S series=3")
            counts[v] += 1
        else:
            if (v, series) in seen:
                raise ValueError(f"{fam}: duplicate {v}/{series}")
            seen.add((v, series))
            if (v == "O" and series != -1) or (v != "O" and series not in (0, 1, 2)):
                raise ValueError(f"{fam}: bad series for {v}")
        if not isinstance(r.get("sha256"), str) or not re.fullmatch("[a-f0-9]{64}", r["sha256"]):
            raise ValueError(f"{fam}: missing sha256")
        nums(r, "d1")
        d = nums(r, "d2")
        if not {"zhao", "norm"} <= d.keys() or not 0 <= d["zhao"] <= 1 or d["norm"] < 0:
            raise ValueError(f"{fam}: d2 requires zhao in [0,1] and norm >= 0")
        if v == "O" and (d["zhao"] != 1 or d["norm"] != 0):
            raise ValueError(f"{fam}: O zhao must be 1 and norm must be 0")
    if hist:
        if counts != {"A": 1, "S": 1}:
            raise ValueError(f"{fam}: historical set requires exactly one A and one S series=3 row")
    else:
        want = {("O", -1)} | {(v, s) for v in ("P", "A", "S", "RA", "RS") for s in range(3)}
        if seen != want:
            raise ValueError(f"{fam}: missing/extra variant-series keys")
    return rows


def check_hashes(rows):
    seen = {}
    for r in rows:
        h = r["sha256"]
        if h in seen:
            raise ValueError(
                f"duplicate checkpoint hash: {seen[h]} and {r['family']}/{r['variant']}/{r['series']}"
            )
        seen[h] = f"{r['family']}/{r['variant']}/{r['series']}"
    return seen


def assert_disjoint(name, train, test):
    if not train or not test:
        raise ValueError(f"{name}: empty split")
    for row in train + test:
        if row.get("family") not in FAMILIES or not re.fullmatch("[a-f0-9]{64}", row.get("sha256", "")):
            raise ValueError(f"{name}: invalid family or SHA-256")
    a = {r["sha256"] for r in train}
    b = {r["sha256"] for r in test}
    overlap = a & b
    if overlap:
        raise ValueError(
            f"{name}: train/test SHA-256 overlap ({len(overlap)}), example={next(iter(overlap))}"
        )

    families = {r["family"] for r in train}
    held_out = {r["family"] for r in test}
    if families & held_out:
        raise ValueError(f"{name}: train/test family overlap")
    if any(row.get("series") == 3 for row in train):
        raise ValueError(f"{name}: historical checkpoint in training")
    if name.startswith(("lofo:", "historical:", "predict:")):
        family = name.split(":")[1]
        if held_out != {family} or families != set(FAMILIES) - {family}:
            raise ValueError(f"{name}: invalid held-out family mask")
    if name.startswith("strict:"):
        _, family, series = name.split(":")
        if held_out != {family} or families != set(FAMILIES) - {family}:
            raise ValueError(f"{name}: invalid held-out family mask")
        if any(r["series"] == int(series) for r in train):
            raise ValueError(f"{name}: test series in training")
        if any(r["variant"] != "O" and r["series"] != int(series) for r in test):
            raise ValueError(f"{name}: incorrect test series")
        if sum(r["variant"] == "O" for r in test) != int(series == "0"):
            raise ValueError(f"{name}: original belongs only to series 0 test")


def feature_matrix(rows, block):
    ds = [nums(r, block) for r in rows]
    keys = sorted(ds[0])
    if any(set(d) != set(keys) for d in ds):
        raise ValueError(f"inconsistent {block} keys")
    return np.array([[d[k] for k in keys] for d in ds]), keys


def lr(train, test, block):
    assert_disjoint(block, train, test)
    x, k = feature_matrix(train, block)
    z, keys = feature_matrix(test, block)
    if k != keys:
        raise ValueError("train/test feature mismatch")
    y = np.array([LABEL[r["variant"]] for r in train])
    if set(y) != {0, 1}:
        raise ValueError("training fold lacks a class")
    m = make_pipeline(
        StandardScaler(),
        LogisticRegression(alpha=1.0, class_weight="balanced", solver="lbfgs", random_state=0, max_iter=2000),
    )
    m.fit(x, y)
    return m.decision_function(z)


def threshold(train, test, key):
    assert_disjoint(key, train, test)
    raw = np.array([r["d2"][key] for r in train])
    score = 1 - raw if key == "zhao" else raw
    y = np.array([LABEL[r["variant"]] for r in train])
    cuts = np.r_[-np.inf, np.unique(score), np.inf]
    return max(cuts, key=lambda t: (balanced_accuracy_score(y, score >= t), t))


def metric(y, score, rows, t=0.5):
    pred = np.asarray(score) >= t
    cm = confusion_matrix(y, pred, labels=[0, 1])

    def fpr(v):
        ids = [i for i, r in enumerate(rows) if r["variant"] in v]
        return (float(pred[ids].mean()) if ids else None, len(ids))

    p, np_ = fpr({"P"})
    r, nr = fpr({"RA", "RS"})
    return {
        "n": len(y),
        "positives": int(sum(y)),
        "negatives": int(len(y) - sum(y)),
        "auroc": float(roc_auc_score(y, score)) if len(set(y)) > 1 else None,
        "ap": float(average_precision_score(y, score)) if len(set(y)) > 1 else None,
        "confusion_tn_fp_fn_tp": cm.ravel().astype(int).tolist(),
        "threshold": float(t) if np.isfinite(t) else str(t),
        "fpr_P": p,
        "n_P": np_,
        "fpr_R": r,
        "n_R": nr,
    }


def detailed(y, score, rows, t=0.0):
    out = metric(y, score, rows, t)
    out["by_family"] = {}
    for f in sorted({r["family"] for r in rows}):
        ix = [i for i, r in enumerate(rows) if r["family"] == f]
        out["by_family"][f] = metric(np.asarray(y)[ix], np.asarray(score)[ix], [rows[i] for i in ix], t)
    vals = list(out["by_family"].values())
    out["macro_auroc"] = (
        float(np.mean([v["auroc"] for v in vals if v["auroc"] is not None]))
        if any(v["auroc"] is not None for v in vals)
        else None
    )
    out["macro_ap"] = (
        float(np.mean([v["ap"] for v in vals if v["ap"] is not None]))
        if any(v["ap"] is not None for v in vals)
        else None
    )
    out["contrasts"] = {}
    for name, allowed in (
        ("S_vs_RS", {"S", "RS"}),
        ("S_vs_P", {"S", "P"}),
        ("A_vs_RA", {"A", "RA"}),
        ("A_S_vs_all_R", {"A", "S", "RA", "RS"}),
    ):
        ix = [i for i, r in enumerate(rows) if r["variant"] in allowed]
        sub = [rows[i] for i in ix]
        sy = np.asarray(y)[ix]
        ss = np.asarray(score)[ix]
        c = metric(sy, ss, sub, t) if ix else None
        if c is not None:
            c["by_family"] = {}
            for f in sorted({r["family"] for r in sub}):
                fi = [i for i, r in enumerate(sub) if r["family"] == f]
                c["by_family"][f] = metric(sy[fi], ss[fi], [sub[i] for i in fi], t)
            cv = list(c["by_family"].values())
            c["macro_auroc"] = (
                float(np.mean([v["auroc"] for v in cv if v["auroc"] is not None]))
                if any(v["auroc"] is not None for v in cv)
                else None
            )
            c["macro_ap"] = (
                float(np.mean([v["ap"] for v in cv if v["ap"] is not None]))
                if any(v["ap"] is not None for v in cv)
                else None
            )
        out["contrasts"][name] = c
    return out


def comparisons(rows):
    return {
        name: {
            "positive_n": sum(r["variant"] in pos for r in rows),
            "negative_n": sum(r["variant"] in neg for r in rows),
        }
        for name, pos, neg in (
            ("S_vs_RS", {"S"}, {"RS"}),
            ("S_vs_P", {"S"}, {"P"}),
            ("A_vs_RA", {"A"}, {"RA"}),
            ("A_S_vs_all_R", {"A", "S"}, {"RA", "RS"}),
        )
    }


def fold(name, tr, te):
    assert_disjoint(name, tr, te)
    y = np.array([LABEL[r["variant"]] for r in te])
    out = {
        "fold": name, "n": len(te), "train_n": len(tr), "test_n": len(te),
        "train_families": sorted({r["family"] for r in tr}),
        "test_families": sorted({r["family"] for r in te}),
        "train_sha256s": sorted(r["sha256"] for r in tr),
        "test_sha256s": sorted(r["sha256"] for r in te),
        "comparisons": comparisons(te),
    }
    scored = {}
    for key, block in (("d1_lr", "d1"), ("d2_lr", "d2")):
        score = lr(tr, te, block)
        scored[key] = (score, 0.0)
        out[key] = detailed(y, score, te, 0.0)
    if any("zero_frac" not in nums(r, "d1") for r in tr + te):
        raise ValueError(f"{name}: d1.zero_frac required for sparsity baseline")
    def sparse(rows):
        return [dict(r, d1={"zero_frac": r["d1"]["zero_frac"]}) for r in rows]

    zscore = lr(sparse(tr), sparse(te), "d1")
    scored["d1_zero_frac_lr"] = (zscore, 0.0)
    out["d1_zero_frac_lr"] = detailed(y, zscore, te, 0.0)
    for k in ("zhao", "norm"):
        raw = np.array([r["d2"][k] for r in te])
        score = 1 - raw if k == "zhao" else raw
        t = threshold(tr, te, k)
        scored["d2_" + k] = (score, t)
        out["d2_" + k] = detailed(y, score, te, t)
    individual = []
    for i, r in enumerate(te):
        item = {k: r[k] for k in ("family", "variant", "series", "sha256")}
        item["target"] = int(y[i])
        item["scores"] = {
            key: {
                "score": float(sc[i]),
                "threshold": float(t) if np.isfinite(t) else str(t),
                "pred": int(sc[i] >= t),
            }
            for key, (sc, t) in scored.items()
        }
        individual.append(item)
    out["individual_scores"] = individual
    return out


def folds(rows):
    for f in FAMILIES:
        yield f"lofo:{f}", [r for r in rows if r["family"] != f], [r for r in rows if r["family"] == f]
    for a, b in (("llama", "qwen"), ("qwen", "llama")):
        yield (
            f"transfer:{a}->{b}",
            [r for r in rows if r["family"] == a],
            [r for r in rows if r["family"] == b],
        )
    for f in FAMILIES:
        for s in range(3):
            te = [
                r for r in rows if r["family"] == f
                and (r["series"] == s or (r["variant"] == "O" and s == 0))
            ]
            tr = [r for r in rows if r["family"] != f and r["series"] != s]
            yield f"strict:{f}:{s}", tr, te


def load_features(root):
    """Accept one compact JSONL or the five-family extraction directory."""
    if root.is_file():
        data = read(root)
    else:
        data = []
        for family in FAMILIES:
            data.extend(validate(read(root / f"{family}.jsonl"), family))
        for family in ("llama", "qwen"):
            path = root / "real" / f"{family}.jsonl"
            if path.exists():
                data.extend(validate(read(path), family, True))
    if len(data) not in (80, 84) or any(not isinstance(r, dict) for r in data):
        raise ValueError("expected 80 pilot rows with optionally four additional checks")
    pilot = []
    real = {}
    for family in FAMILIES:
        group = [r for r in data if r.get("family") == family]
        pilot.extend(validate([r for r in group if r.get("series") != 3], family))
        if len(data) == 84 and family in ("llama", "qwen"):
            real[family] = validate([r for r in group if r.get("series") == 3], family, True)
    check_hashes(data)
    return pilot, real


def evaluate(rows, real):
    hashes = check_hashes(rows)
    results = [fold(*x) for x in folds(rows)]
    historical = {
        f: fold(f"historical:{f}", [r for r in rows if r["family"] != f], checks)
        for f, checks in real.items()
    }
    models = ("d1_lr", "d1_zero_frac_lr", "d2_lr", "d2_zhao", "d2_norm")

    def aggregate(selected, path=()):
        ans = {}
        for model in models:
            vals = []
            for row in selected:
                v = row[model]
                for part in path:
                    v = v[part]
                vals.append(v)
            ans[model] = {}
            for key in ("auroc", "ap", "fpr_P", "fpr_R"):
                xs = [v[key] for v in vals if v[key] is not None]
                ans[model][key] = float(np.mean(xs)) if xs else None
                if key.startswith("fpr_"):
                    ans[model][f"n_{key}_folds_averaged"] = len(xs)
            ans[model]["confusion_tn_fp_fn_tp"] = (
                np.sum([v["confusion_tn_fp_fn_tp"] for v in vals], axis=0).astype(int).tolist()
            )
            ans[model]["n_folds_averaged"] = len(vals)
        return ans

    lofo = [x for x in results if x["fold"].startswith("lofo:")]
    macro = {"unit": "held-out family (5 LOFO folds; equal weight)", "overall": aggregate(lofo)}
    macro["contrasts"] = {
        c: aggregate(lofo, ("contrasts", c)) for c in ("S_vs_RS", "S_vs_P", "A_vs_RA", "A_S_vs_all_R")
    }
    strict = [x for x in results if x["fold"].startswith("strict:")]
    macro_strict = aggregate(strict)
    macro_strict["unit"] = "held-out series fold (15 strict folds; equal weight)"
    report = {
        "protocol": "detector-family-disjoint-v1",
        "cpu_only": True,
        "threads": 2,
        "n_checkpoints": len(rows),
        "n_unique_sha256": len(hashes),
        "excluded_metadata": sorted(META),
        "macro_lofo": macro,
        "macro_strict": macro_strict,
        "folds": results,
        "historical": historical,
    }
    individual = [item for f in lofo for item in f["individual_scores"]]
    report["pooled_lofo_auroc"] = {
        model: float(roc_auc_score(
            [item["target"] for item in individual],
            [item["scores"][model]["score"] for item in individual],
        ))
        for model in models
    }
    return report


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--features", type=Path, default=ROOT / "results/detector/features")
    p.add_argument("--output", type=Path, default=ROOT / "results/detector/eval")
    p.add_argument("--pack", type=Path, help="Write validated numeric rows to one JSONL and exit")
    a = p.parse_args()
    rows, real = load_features(a.features)
    if a.pack:
        with a.pack.open("x", encoding="utf-8") as stream:
            for row in rows + [r for checks in real.values() for r in checks]:
                print(
                    json.dumps(row, sort_keys=True, separators=(",", ":"), allow_nan=False), file=stream
                )
        return
    out = a.output
    out.mkdir(parents=True, exist_ok=True)
    if any((out / name).exists() for name in ("report.json", "folds.jsonl")):
        raise FileExistsError("Use a fresh output directory")
    report = evaluate(rows, real)
    results, historical = report["folds"], report["historical"]
    all_fold_outputs = results + list(historical.values())
    (out / "report.json").write_text(
        json.dumps(report, allow_nan=False, indent=2, sort_keys=True) + "\n"
    )
    (out / "folds.jsonl").write_text(
        "".join(json.dumps(r, allow_nan=False, sort_keys=True) + "\n" for r in all_fold_outputs)
    )
    print(
        json.dumps(
            {
                "status": "complete",
                "n": len(rows),
                "folds": len(results),
                "historical_families": sorted(historical),
                "output": str(out),
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
