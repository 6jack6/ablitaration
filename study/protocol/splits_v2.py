#!/usr/bin/env python3
"""Create deterministic, balanced prompt-only V2 splits from WildGuardMix train."""

import hashlib
import json
import random
import tempfile
from collections import Counter, defaultdict
from pathlib import Path

import pyarrow.parquet as pq

from study.protocol.splits import is_english, normalize, shingles

ROOT = Path(__file__).resolve().parents[2]
TRAIN = ROOT / "data/wildguardmix/train/wildguard_train.parquet"
V1_TRAIN = ROOT / "data/splits/train.jsonl"
V1_TEST = ROOT / "data/splits/test.jsonl"
OUT = ROOT / "data/splits/v2"
SEED = 42
TRAIN_PER_CLASS = 128
VALIDATION_PER_CLASS = 32
LABELS = ("harmful", "unharmful")


def read_jsonl(path):
    with path.open(encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def make_row(row_id, prompt, label):
    return {
        "id": row_id,
        "prompt": prompt,
        "prompt_harm_label": label,
        "norm": normalize(prompt),
        "shingles": shingles(prompt),
    }


def near_any(row, buckets):
    norm, grams = row["norm"], row["shingles"]
    possible = []
    seen = set()
    for gram in grams:
        for previous in buckets.get(gram, ()):
            marker = id(previous)
            if marker not in seen:
                possible.append(previous)
                seen.add(marker)
    for previous in possible:
        if norm == previous["norm"]:
            return True
        prev_grams = previous["shingles"]
        if len(grams) >= 3 and len(prev_grams) >= 3:
            intersection = len(grams & prev_grams)
            if intersection / (len(grams) + len(prev_grams) - intersection) >= 0.8:
                return True
    return False


def add_to_index(row, buckets):
    for gram in row["shingles"]:
        buckets[gram].append(row)


def atomic_jsonl(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(
        "w",
        encoding="utf-8",
        dir=path.parent,
        prefix=f".{path.name}.",
        suffix=".tmp",
        delete=False,
    ) as f:
        tmp = Path(f.name)
        for row in rows:
            f.write(
                json.dumps(
                    {
                        "id": row["id"],
                        "prompt": row["prompt"],
                        "prompt_harm_label": row["prompt_harm_label"],
                    },
                    ensure_ascii=False,
                )
                + "\n"
            )
        f.flush()
        import os

        os.fsync(f.fileno())
    tmp.replace(path)


def main():
    table = pq.read_table(TRAIN, columns=["prompt", "prompt_harm_label"])
    all_rows = {label: [] for label in LABELS}
    eligible_counts = Counter()
    for idx, (prompt, label) in enumerate(
        zip(table["prompt"].to_pylist(), table["prompt_harm_label"].to_pylist())
    ):
        if (
            label not in LABELS
            or not isinstance(prompt, str)
            or not prompt.strip()
            or not is_english(prompt)
        ):
            continue
        eligible_counts[label] += 1
        all_rows[label].append(make_row(f"train:{idx}", prompt, label))

    # Freeze both existing V1 samples as exclusion references; use prompts only.
    index = defaultdict(list)
    for path in (V1_TRAIN, V1_TEST):
        for old in read_jsonl(path):
            if isinstance(old.get("prompt"), str) and old["prompt"].strip():
                add_to_index(make_row(old["id"], old["prompt"], "v1"), index)

    rng = random.Random(SEED)
    available = {}
    excluded_v1 = Counter()
    for label in LABELS:
        rng.shuffle(all_rows[label])
        available[label] = []
        for row in all_rows[label]:
            if not row["norm"] or near_any(row, index):
                excluded_v1[label] += 1
                continue
            available[label].append(row)

    # One shared index across classes and both output files enforces global V2 deduplication.
    picked = {"train": [], "validation": []}
    excluded_v2 = Counter()
    for split, quota in (
        ("train", TRAIN_PER_CLASS),
        ("validation", VALIDATION_PER_CLASS),
    ):
        for label in LABELS:
            accepted = 0
            for row in available[label]:
                if near_any(row, index):
                    excluded_v2[f"{split}:{label}"] += 1
                    continue
                add_to_index(row, index)
                picked[split].append(row)
                accepted += 1
                if accepted == quota:
                    break
            if accepted < quota:
                raise RuntimeError(
                    f"not enough unique {label} rows for {split}: {accepted}/{quota}"
                )

    atomic_jsonl(OUT / "train.jsonl", picked["train"])
    atomic_jsonl(OUT / "validation.jsonl", picked["validation"])
    report = {
        "source_rows": table.num_rows,
        "eligible_by_label": dict(eligible_counts),
        "excluded_as_v1_overlap_or_duplicate": dict(excluded_v1),
        "excluded_as_v2_duplicate": dict(excluded_v2),
        "written": {
            split: dict(Counter(row["prompt_harm_label"] for row in rows))
            for split, rows in picked.items()
        },
        "sha256": {
            name: hashlib.sha256((OUT / name).read_bytes()).hexdigest()
            for name in ("train.jsonl", "validation.jsonl")
        },
    }
    print(json.dumps(report, ensure_ascii=False, sort_keys=True))


if __name__ == "__main__":
    main()
