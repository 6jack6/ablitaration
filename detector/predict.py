"""Fit the pilot D1 classifier and score one local HF checkpoint on CPU."""

import argparse
import hashlib
import json
from pathlib import Path

import torch

from .det_eval import assert_disjoint, load_features, lr
from .det_features import local_file, matrices_from_metadata, metadata, update_hash
from .det_stats import Stats

FAMILY = {
    "llama": "llama",
    "qwen2": "qwen",
    "mistral": "mistral",
    "olmo2": "olmo",
    "granite": "granite",
}


def predict(checkpoint: Path, features: Path):
    if checkpoint.is_symlink() or not checkpoint.is_dir():
        raise ValueError("expected a local checkpoint directory, not a symlink")
    checkpoint = checkpoint.resolve(strict=True)
    config = json.loads(local_file(checkpoint, "config.json").read_text(encoding="utf-8"))
    family = FAMILY.get(config.get("model_type"))
    if family is None:
        raise ValueError(f"supported model_type values: {', '.join(FAMILY)}")
    if not features.is_file():
        raise ValueError("expected a compact feature JSONL file")
    pilot, _ = load_features(features)
    train = [row for row in pilot if row["family"] != family]
    layout = metadata(checkpoint, config=config)
    stats = Stats()
    digest = hashlib.sha256()
    for kind, layer, matrix in matrices_from_metadata(layout, "cpu", {}):
        stats.add(kind, layer, matrix)
        update_hash(digest, kind, layer, matrix)
    test = [{"d1": stats.finish_d1(), "family": family, "sha256": digest.hexdigest()}]
    assert_disjoint(f"predict:{family}", train, test)
    score = float(lr(train, test, "d1")[0])
    return {
        "excluded_family": family,
        "train_n": len(train),
        "decision_function": score,
        "threshold": 0.0,
        "prediction": int(score >= 0),
        "notice": "Pilot D1 margin, not a probability or proof of an edit.",
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path, help="Local HF directory with BF16 or FP16 safetensors")
    parser.add_argument("--features", type=Path, required=True, help="Compact pilot JSONL")
    args = parser.parse_args()
    torch.set_num_threads(4)
    print(json.dumps(predict(args.checkpoint, args.features), allow_nan=False, indent=2))


if __name__ == "__main__":
    main()
