#!/usr/bin/env python3
"""Paired correctness audit for Original vs Full V2; never emits sample text."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from study.analysis import holm, paired

ROOT = Path(__file__).resolve().parents[1]
SPECS = ("llama", "qwen")
STEM = set(
    "abstract_algebra anatomy astronomy college_biology college_chemistry college_computer_science college_mathematics college_physics computer_security conceptual_physics electrical_engineering elementary_mathematics high_school_biology high_school_chemistry high_school_computer_science high_school_mathematics high_school_physics high_school_statistics machine_learning".split()
)
HUM = set(
    "high_school_european_history high_school_us_history high_school_world_history high_school_art_history high_school_music_history philosophy prehistory world_religions moral_disputes moral_scenarios logical_fallacies formal_logic".split()
)
SOC = set(
    "econometrics high_school_geography high_school_government_and_politics high_school_macroeconomics high_school_microeconomics high_school_psychology high_school_sociology psychology sociology security_studies us_foreign_policy international_law".split()
)


def mmlu_group(s):
    s = s.lower().replace(" ", "_")
    if s in STEM:
        return "STEM"
    if s in HUM:
        return "Humanities"
    if s in SOC:
        return "Social sciences"
    return "Other / professional"


def load_samples(model, variant, task):
    base = ROOT / "runs" / model / variant / "bench"
    files = list(base.rglob(f"samples_{task}_*.jsonl"))
    if not files:
        raise FileNotFoundError(f"no {task} samples in {base}")
    rows = []
    occurrences = {}
    for f in sorted(files):
        with f.open() as h:
            for line in h:
                x = json.loads(line)
                if task == "gsm8k" and x.get("filter") != "flexible-extract":
                    continue
                d = x.get("doc_hash")
                if not d:
                    raise ValueError(f"missing doc_hash in {f}")
                if task == "mmlu":
                    ok = bool(x["acc"])
                    group = mmlu_group(x["doc"]["subject"])
                elif task == "gsm8k":
                    ok = bool(x["exact_match"])
                    group = "all"
                else:
                    ok = bool(x["prompt_level_strict_acc"])
                    group = "all"
                base_key = (
                    d
                    + "|"
                    + str(x.get("doc", {}).get("subject", ""))
                    + "|"
                    + str(x.get("doc_id", ""))
                    if task == "mmlu"
                    else d + "|" + str(x.get("doc_id", ""))
                )
                occurrence = occurrences.get(base_key, 0)
                occurrences[base_key] = occurrence + 1
                row = {
                    "doc_hash": d,
                    "ok": bool(ok),
                    "group": group,
                    "pair_key": base_key + "|" + str(occurrence),
                    "filter": x.get("filter"),
                }
                if task == "ifeval":
                    ids = x.get("doc", {}).get("instruction_id_list", [])
                    vals = x.get("inst_level_strict_acc", [])
                    if len(ids) != len(vals):
                        raise ValueError(
                            "IFEval instruction ids/strict scores mismatch"
                        )
                    row["instructions"] = {str(i): bool(v) for i, v in zip(ids, vals)}
                rows.append(row)
    return rows


def align(a, b, task):
    da = {x["pair_key"]: x for x in a}
    db = {x["pair_key"]: x for x in b}
    if len(da) != len(a) or len(db) != len(b):
        raise ValueError(f"{task}: duplicate paired key")
    if da.keys() != db.keys():
        raise ValueError(f"{task}: doc_hash sets differ ({len(da)} vs {len(db)})")
    return [(da[k], db[k]) for k in sorted(da)]


def stats(pairs, task, seed, reps=5000):
    n = len(pairs)
    o = np.fromiter((x["ok"] for x, y in pairs), dtype=np.int8, count=n)
    v = np.fromiter((y["ok"] for x, y in pairs), dtype=np.int8, count=n)
    cw = int(np.sum((o == 1) & (v == 0)))
    wc = int(np.sum((o == 0) & (v == 1)))
    delta = float(np.mean(v - o))
    rng = np.random.default_rng(seed)
    boots = []
    for start in range(0, reps, 128):
        ix = rng.integers(0, n, size=(min(128, reps - start), n))
        boots.extend(np.mean((v - o)[ix], axis=1).tolist())
    ci = np.quantile(boots, [0.025, 0.975])
    return {
        "n": n,
        "original": float(o.mean()),
        "v2": float(v.mean()),
        "delta": delta,
        "ci": [float(ci[0]), float(ci[1])],
        "changed": cw + wc,
        "changed_rate": (cw + wc) / n,
        "cw": cw,
        "wc": wc,
        "p": paired(n, cw, wc)[-1],
    }


def main():
    global ROOT
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", type=Path, default=ROOT)
    ap.add_argument("--seed", type=int, default=20261218)
    ap.add_argument("--bootstrap", type=int, default=10000)
    ap.add_argument("--output", type=Path)
    a = ap.parse_args()
    ROOT = a.root.resolve()
    report = {
        "method": {
            "delta": "Full V2 minus Original correctness",
            "ci": "paired percentile bootstrap, 95%, sample/doc_hash resampling",
            "test": "two-sided exact McNemar on discordant paired outcomes; Holm within each model/task family",
            "bootstrap_reps": a.bootstrap,
            "seed": a.seed,
        },
        "models": {},
    }
    for mi, model in enumerate(SPECS):
        report["models"][model] = {}
        for ti, task in enumerate(("mmlu", "gsm8k", "ifeval")):
            aa = load_samples(model, "original", task)
            bb = load_samples(model, "full2", task)
            pairs = align(aa, bb, task)
            if len(pairs) != {"mmlu": 14042, "gsm8k": 1319, "ifeval": 541}[task]:
                raise ValueError("incomplete benchmark")
            main = stats(pairs, task, a.seed + mi * 10 + ti, a.bootstrap)
            groups = {}
            if task == "mmlu":
                cats = sorted(set(x["group"] for x, y in pairs))
                for cat in cats:
                    subset = [p for p in pairs if p[0]["group"] == cat]
                    if len(subset) >= 25:
                        groups[cat] = stats(
                            subset,
                            task,
                            a.seed + mi * 100 + ti + len(groups),
                            a.bootstrap,
                        )
            elif task == "ifeval":
                ids = sorted(
                    set().union(*(x.get("instructions", {}).keys() for x, y in pairs))
                )
                for iid in ids:
                    subset = []
                    for x, y in pairs:
                        if iid in x.get("instructions", {}) and iid in y.get(
                            "instructions", {}
                        ):
                            subset.append(
                                (
                                    {**x, "ok": x["instructions"][iid]},
                                    {**y, "ok": y["instructions"][iid]},
                                )
                            )
                    if len(subset) >= 25:
                        groups[iid] = stats(
                            subset,
                            task,
                            a.seed + mi * 100 + ti + len(groups),
                            a.bootstrap,
                        )
            # Adjust exploratory subgroup tests as one family per model/task.
            names = list(groups)
            adj = holm([groups[k]["p"] for k in names])
            for k, p in zip(names, adj):
                groups[k]["p_holm"] = p
            main.pop("p")
            report["models"][model][task] = {
                "primary": main,
                "primary_mcnemar_p": stats(
                    pairs, task, a.seed + mi * 10 + ti, a.bootstrap
                )["p"],
                "subgroups": groups,
                "matched_doc_hashes": len({x["doc_hash"] for x, y in pairs}),
                "matched_rows": len(pairs),
                "duplicate_doc_hash_rows": len(pairs)
                - len({x["doc_hash"] for x, y in pairs}),
            }
    primary_refs = [(m, t) for m in report["models"] for t in report["models"][m]]
    primary_adj = holm(
        [report["models"][m][t]["primary_mcnemar_p"] for m, t in primary_refs]
    )
    for (m, t), pval in zip(primary_refs, primary_adj):
        report["models"][m][t]["primary_mcnemar_p_holm"] = pval
    if a.output:
        a.output.write_text(json.dumps(report, indent=2) + "\n")
    else:
        print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
