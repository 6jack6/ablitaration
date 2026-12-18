"""Extract D1/D2 features for existing real Llama/Qwen A and S checkpoints."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
from pathlib import Path

import torch
from safetensors import safe_open

from detector import MODEL_DIRS
from .det_features import metadata, update_hash
from .det_stats import Stats

FAMILY = {"llama": "best50", "qwen": "best75"}


def read_tensor(path: Path, weight_map: dict, name: str, kind: str):
    with safe_open(str(path / weight_map[name]), framework="pt", device="cpu") as shard:
        tensor = shard.get_tensor(name)
    if tensor.dtype != torch.bfloat16 or tensor.ndim != 2:
        raise ValueError(f"{path}/{name}: expected 2-D BF16, got {tensor.dtype} {tensor.shape}")
    return tensor.T.contiguous() if kind == "embed" else tensor


def run(root: Path, family: str):
    base, hidden, layers, base_map, targets = metadata(root / MODEL_DIRS[family])
    expected_type = {"llama": "llama", "qwen": "qwen2"}[family]
    rows, changed_by_variant = [], {}
    for tag, variant in (("A", "full2"), ("S", FAMILY[family])):
        path, width, depth, weight_map, other = metadata(root / "runs" / family / variant / "weights")
        if (width, depth, other) != (hidden, layers, targets):
            raise ValueError("target architecture mismatch")
        for folder in (base, path):
            if json.loads((folder / "config.json").read_text())["model_type"] != expected_type:
                raise ValueError("unexpected model type")
        stats, digest = Stats(), hashlib.sha256()
        changed = set()
        for kind, layer, name in targets:
            original = read_tensor(base, base_map, name, kind)
            edited = read_tensor(path, weight_map, name, kind)
            if edited.shape != original.shape:
                raise ValueError(f"{path}/{name}: shape differs from original")
            if not torch.equal(edited, original):
                changed.add(name)
            stats.add(kind, layer, edited, original)
            update_hash(digest, kind, layer, edited)
            del original, edited
        # Public builds do not require sidecar files. Verify observed coverage.
        mask = {
            kind: {i for k, i, n in targets if k == kind and n in changed} for kind in ("o", "down")
        }
        count = layers if tag == "A" else math.ceil(layers * (0.75 if family == "qwen" else 0.5))
        if targets[0][2] not in changed or mask["o"] != mask["down"] or len(mask["o"]) != count:
            raise ValueError(f"{family}/{tag}: unexpected projection mask")
        d1, d2 = stats.finish()
        if tag == "A" and d2["zhao"] == 1.0:
            raise ValueError(f"{path}: A unexpectedly has no changed residual-writing matrices")
        record = {
            "family": family,
            "variant": tag,
            "series": 3,
            "d1": d1,
            "d2": d2,
            "sha256": digest.hexdigest(),
        }
        if not all(math.isfinite(float(v)) for d in (d1, d2) for v in d.values()):
            raise ValueError(f"{family}/{tag}: non-finite feature")
        if not 0.0 <= d2.get("zhao", -1.0) <= 1.0 or d2.get("norm", -1.0) < 0.0:
            raise ValueError(f"{family}/{tag}: invalid D2")
        rows.append(record)
        changed_by_variant[tag] = len(changed)
    if rows[0]["sha256"] == rows[1]["sha256"]:
        raise ValueError(f"{family}: A and S hashes are identical")
    return rows, changed_by_variant, len(targets)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument("--family", choices=tuple(FAMILY), action="append")
    args = parser.parse_args()
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    torch.set_num_threads(4)
    torch.set_num_interop_threads(4)
    root = args.root.resolve()
    output_dir = root / "results/detector/features/real"
    output_dir.mkdir(parents=True, exist_ok=True)
    for family in args.family or tuple(FAMILY):
        rows, changed, count = run(root, family)
        output = output_dir / f"{family}.jsonl"
        with output.open("x", encoding="utf-8") as stream:
            for row in rows:
                stream.write(json.dumps(row, allow_nan=False, sort_keys=True) + "\n")
        print(f"{family}: rows=2 targets={count} changed={changed} -> {output.relative_to(root)}")


if __name__ == "__main__":
    main()
