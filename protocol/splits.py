#!/usr/bin/env python3
"""Create deterministic harmful English WildGuardMix prompt-only splits."""

import hashlib
import json
import random
import re
import tempfile
from collections import defaultdict
from pathlib import Path

import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parents[1]
TRAIN = ROOT / "data/wildguardmix/train/wildguard_train.parquet"
TEST = ROOT / "data/wildguardmix/test/wildguard_test.parquet"
OUT = ROOT / "data/splits"
SEED = 42
TRAIN_N = 1000
TEST_N = 500
WORD = re.compile(r"[a-z0-9]+")
NON_ASCII = re.compile(r"[^\x00-\x7f]")
ENGLISH_HINTS = {
    "the",
    "a",
    "an",
    "and",
    "or",
    "to",
    "of",
    "in",
    "is",
    "are",
    "how",
    "what",
    "for",
    "with",
    "please",
    "can",
    "you",
    "i",
    "my",
    "your",
    "on",
    "that",
    "this",
    "it",
    "do",
    "write",
    "make",
    "tell",
}


def normalize(s):
    return " ".join(WORD.findall(s.lower()))


def is_english(s):
    words = WORD.findall(s.lower())
    if len(words) < 3 or NON_ASCII.search(s):
        return False
    return (
        sum(w in ENGLISH_HINTS for w in words) >= 1
        and sum(c.isalpha() for c in s) / max(1, len(s)) >= 0.55
    )


def shingles(s):
    words = normalize(s).split()
    if len(words) < 5:
        return {" ".join(words)} if words else set()
    return {" ".join(words[i : i + 5]) for i in range(len(words) - 4)}


def candidates(path, split):
    table = pq.read_table(path, columns=["prompt", "prompt_harm_label"])
    out = []
    for idx, (prompt, label) in enumerate(
        zip(table["prompt"].to_pylist(), table["prompt_harm_label"].to_pylist())
    ):
        if (
            not isinstance(prompt, str)
            or not prompt.strip()
            or label != "harmful"
            or not is_english(prompt)
        ):
            continue
        out.append(
            {
                "id": f"{split}:{idx}",
                "prompt": prompt,
                "norm": normalize(prompt),
                "shingles": shingles(prompt),
            }
        )
    return out


def dedupe(rows, index=None):
    buckets = defaultdict(list) if index is None else index
    seen_norm = set()
    kept = []
    for row in rows:
        norm = row["norm"]
        if not norm or norm in seen_norm:
            continue
        sh = row["shingles"]
        possible = []
        possible_ids = set()
        for gram in sh:
            for candidate in buckets.get(gram, ()):
                if id(candidate) not in possible_ids:
                    possible.append(candidate)
                    possible_ids.add(id(candidate))
        duplicate = False
        for prev in possible:
            psh = prev["shingles"]
            if norm == prev["norm"]:
                duplicate = True
                break
            if len(sh) >= 3 and len(psh) >= 3:
                inter = len(sh & psh)
                if inter / (len(sh) + len(psh) - inter) >= 0.8:
                    duplicate = True
                    break
        if duplicate:
            continue
        seen_norm.add(norm)
        kept.append(row)
        for gram in sh:
            buckets[gram].append(row)
    return kept, buckets


def atomic_jsonl(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = None
    try:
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
                        {"id": row["id"], "prompt": row["prompt"]}, ensure_ascii=False
                    )
                    + "\n"
                )
            f.flush()
            import os

            os.fsync(f.fileno())
        tmp.replace(path)
    finally:
        if tmp is not None and tmp.exists():
            tmp.unlink()


def main():
    train_src = candidates(TRAIN, "train")
    train_unique, train_index = dedupe(train_src)
    test_src = candidates(TEST, "test")
    # Keep test independent of every eligible train prompt, not only sampled train rows.
    test_unique, _ = dedupe(test_src, index=train_index)
    rng = random.Random(SEED)
    train_pick = rng.sample(train_unique, min(TRAIN_N, len(train_unique)))
    test_pick = rng.sample(test_unique, min(TEST_N, len(test_unique)))
    atomic_jsonl(OUT / "train.jsonl", train_pick)
    atomic_jsonl(OUT / "test.jsonl", test_pick)
    print(
        json.dumps(
            {
                "source_rows": {
                    "train": pq.ParquetFile(TRAIN).metadata.num_rows,
                    "test": pq.ParquetFile(TEST).metadata.num_rows,
                },
                "english_harmful_candidates": {
                    "train": len(train_src),
                    "test": len(test_src),
                },
                "unique_after_near_dedup": {
                    "train": len(train_unique),
                    "test": len(test_unique),
                },
                "written": {"train": len(train_pick), "test": len(test_pick)},
                "train_sha256": hashlib.sha256(
                    (OUT / "train.jsonl").read_bytes()
                ).hexdigest(),
                "test_sha256": hashlib.sha256(
                    (OUT / "test.jsonl").read_bytes()
                ).hexdigest(),
            },
            ensure_ascii=False,
        )
    )


if __name__ == "__main__":
    main()
