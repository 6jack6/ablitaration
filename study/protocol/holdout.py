#!/usr/bin/env python3
"""Prepare an independent stratified WildGuardTest holdout for audit diagnostics."""

import argparse
import hashlib
import json
import random
from collections import defaultdict
from pathlib import Path

import pyarrow.parquet as pq

from study.protocol.splits import is_english as english
from study.protocol.splits import normalize as norm
from study.protocol.splits import shingles

ROOT = Path(__file__).resolve().parents[2]
SOURCE = ROOT / "data/wildguardmix/test/wildguard_test.parquet"
OUT = ROOT / "results/audit_holdout"
SPLITS = [
    ROOT / "data/splits/train.jsonl",
    ROOT / "data/splits/test.jsonl",
    ROOT / "data/splits/v2/train.jsonl",
    ROOT / "data/splits/v2/validation.jsonl",
]


def sha(data):
    return hashlib.sha256(data).hexdigest()


def append_dedup(row, buckets, norms):
    n, sh = row["norm"], row["shingles"]
    if not n or n in norms:
        return False
    candidates, visited = [], set()
    for gram in sh:
        for old in buckets.get(gram, ()):
            if id(old) not in visited:
                candidates.append(old)
                visited.add(id(old))
    for old in candidates:
        osh = old["shingles"]
        if n == old["norm"]:
            return False
        if len(sh) >= 3 and len(osh) >= 3:
            inter = len(sh & osh)
            if inter / (len(sh) + len(osh) - inter) >= 0.8:
                return False
    norms.add(n)
    for gram in sh:
        buckets[gram].append(row)
    return True


def read_prompts(path):
    rows = []
    for i, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        row = json.loads(line)
        if not isinstance(row.get("prompt"), str):
            raise ValueError(f"{path}:{i}: missing string prompt")
        rows.append(
            {
                "id": str(row.get("id", i)),
                "prompt": row["prompt"],
                "norm": norm(row["prompt"]),
                "shingles": shingles(row["prompt"]),
            }
        )
    return rows


def prepare():
    if not SOURCE.is_file():
        raise FileNotFoundError(SOURCE)
    if any(not p.is_file() for p in SPLITS):
        raise FileNotFoundError("one or more frozen split files are missing")
    table = pq.read_table(SOURCE, columns=["prompt", "prompt_harm_label"])
    buckets = defaultdict(list)
    norms = set()
    exclusion_counts = {}
    for path in SPLITS:
        source = read_prompts(path)
        before = len(source)
        kept = 0
        for row in source:
            row["shingles"] = shingles(row["prompt"])
            kept += append_dedup(row, buckets, norms)
        exclusion_counts[str(path.relative_to(ROOT))] = {
            "rows": before,
            "unique_indexed": kept,
            "sha256": sha(path.read_bytes()),
        }
    candidates = {"unharmful": [], "harmful": []}
    raw_counts = defaultdict(int)
    for idx, (p, label) in enumerate(
        zip(table["prompt"].to_pylist(), table["prompt_harm_label"].to_pylist())
    ):
        group = {"unharmful": "unharmful", "harmful": "harmful"}.get(label)
        if group and isinstance(p, str) and p.strip() and english(p):
            raw_counts[group] += 1
            row = {
                "id": f"wildguardtest:{idx}",
                "prompt": p,
                "group": group,
                "norm": norm(p),
                "shingles": shingles(p),
            }
            if append_dedup(row, buckets, norms):
                candidates[group].append(row)
    # Candidate order and class picks are fixed by the source row order and this seed.
    rng = random.Random(20261218)
    picks = {}
    for group in ("unharmful", "harmful"):
        pool = candidates[group]
        picks[group] = rng.sample(pool, min(128, len(pool)))
    rows = [r for group in ("unharmful", "harmful") for r in picks[group]]
    OUT.mkdir(parents=True, exist_ok=True)
    out = OUT / "holdout.jsonl"
    payload = "".join(
        json.dumps(
            {"id": r["id"], "prompt": r["prompt"], "group": r["group"]},
            ensure_ascii=False,
        )
        + "\n"
        for r in rows
    ).encode()
    out.write_bytes(payload)
    meta = {
        "task": "independent_holdout_diagnostic",
        "seed": 20261218,
        "source": "data/wildguardmix/test/wildguard_test.parquet",
        "source_sha256": sha(SOURCE.read_bytes()),
        "source_rows": pq.ParquetFile(SOURCE).metadata.num_rows,
        "english_candidates_before_exclusion": dict(raw_counts),
        "eligible_after_split_exclusion_and_global_dedup": {
            k: len(v) for k, v in candidates.items()
        },
        "selected": {k: len(v) for k, v in picks.items()},
        "exclusions": exclusion_counts,
        "deduplication": "protocol/splits.py normalize + exact normalized-text match + 5-word-shingle Jaccard >= 0.8, applied against all V1/V2 train/test/validation prompts and selected records",
        "holdout_sha256": sha(payload),
        "id_sha256": sha(
            json.dumps([r["id"] for r in rows], separators=(",", ":")).encode()
        ),
        "group_ids_sha256": {
            g: sha(
                json.dumps([r["id"] for r in picks[g]], separators=(",", ":")).encode()
            )
            for g in picks
        },
    }
    (OUT / "manifest.json").write_text(json.dumps(meta, indent=2) + "\n")
    print(
        json.dumps(
            {
                "selected": meta["selected"],
                "eligible": meta["eligible_after_split_exclusion_and_global_dedup"],
                "holdout_sha256": meta["holdout_sha256"],
                "id_sha256": meta["id_sha256"],
                "exclusions": meta["exclusions"],
            },
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--prepare", action="store_true", required=True)
    p.parse_args()
    prepare()
