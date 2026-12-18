"""CPU replay with optional PyTorch: python -m detector.mlp."""

import argparse
import json
from pathlib import Path

import numpy as np
from sklearn.preprocessing import StandardScaler

from detector import feature_ablation as ablation
from detector import normalization as n

SEEDS = tuple(range(10))
EPOCHS = 100
LR = 0.003
WEIGHT_DECAY = 0.01
OUTPUT = n.bracket.RESULTS / "mlp.json"
METRICS = ("roc_auc", "balanced_accuracy", "ap", "projection_roc_auc", "tp", "fp")


def dataset():
    # Keep original variants so n.metrics can identify the 90 projections.
    rows = n.dataset()
    return [
        row | ablation.blocks(features) for row, features in zip(rows, n.with_d3(rows))
    ]


def inputs(train, test):
    for block in ablation.blocks(train[0]):
        x, keys = n.base.feature_matrix(train, block)
        z, other = n.base.feature_matrix(test, block)
        if keys != other:
            raise ValueError("train/test feature mismatch")
        scaler = StandardScaler().fit(x)
        a, b = scaler.transform(x), scaler.transform(z)
        yield block, a, b
        if block in ("d1", "d2", "d3"):
            yield block + "_ln", n.layer_norm(x), n.layer_norm(z)
            yield block + "_standard_ln", n.layer_norm(a), n.layer_norm(b)


def fit_predict(x, y, z, seeds=SEEDS):
    """Independent initializations and AdamW states batched along the seed axis."""
    import torch
    from torch import nn
    from torch.nn import functional as F

    def init(seed):
        torch.random.default_generator.manual_seed(seed)
        return nn.Sequential(
            nn.Linear(x.shape[1], 16),
            nn.GELU(),
            nn.Linear(16, 8),
            nn.GELU(),
            nn.Linear(8, 1),
        )

    with torch.random.fork_rng(devices=[]), torch.device("cpu"):
        models = [init(seed) for seed in seeds]
        params = [
            nn.Parameter(torch.stack(items))
            for items in zip(*(m.parameters() for m in models))
        ]

    def forward(data):
        h = data.expand(len(seeds), -1, -1)
        for i in (0, 2, 4):
            h = torch.baddbmm(params[i + 1][:, None, :], h, params[i].transpose(1, 2))
            if i != 4:
                h = F.gelu(h)
        return h.squeeze(-1)

    def tensor(data):
        return torch.as_tensor(data, dtype=torch.float32, device="cpu")

    train = tensor(x)
    labels = tensor(y).expand(len(seeds), -1)
    weights = tensor(len(y) / (2 * np.bincount(y)[y]))
    optimizer = torch.optim.AdamW(params, lr=LR, weight_decay=WEIGHT_DECAY)
    for _ in range(EPOCHS):
        optimizer.zero_grad(set_to_none=True)
        loss = F.binary_cross_entropy_with_logits(
            forward(train), labels, weight=weights, reduction="none"
        )
        # Sum seed losses so each gradient matches an independent full-batch run.
        loss.mean(dim=1).sum().backward()
        optimizer.step()
    with torch.no_grad():
        return forward(tensor(z)).numpy()


def fold(name, train, test, seeds=SEEDS):
    n.base.assert_disjoint(name, train, test)
    y = np.array([int(r["variant"] in n.bracket.TARGETS) for r in train])
    variants = np.array([r["variant"] for r in test])
    return {
        key: [n.metrics(variants, scores) for scores in fit_predict(x, y, z, seeds)]
        for key, x, z in inputs(train, test)
    }


def summarize(folds):
    macro = {}
    for key in folds[0]:
        macro[key] = {}
        for metric in METRICS:
            values = np.array([[row[metric] for row in f[key]] for f in folds])
            per_seed = (
                values.sum(axis=0) if metric in ("tp", "fp") else values.mean(axis=0)
            )
            macro[key][metric] = {
                "mean": float(per_seed.mean()),
                "std": float(per_seed.std()),
                "values": per_seed.tolist(),
            }
    return {"n_folds": len(folds), "macro": macro}


def evaluate():
    import torch

    torch.set_num_threads(1)
    rows = dataset()
    splits = {"lofo": [], "strict": []}
    for name, train, test in n.base.folds(rows):
        split = name.split(":")[0]
        if split in splits:
            splits[split].append(fold(name, train, test))
    return {
        "n": len(rows),
        "seeds": SEEDS,
        "epochs": EPOCHS,
        "lr": LR,
        "weight_decay": WEIGHT_DECAY,
        "torch": torch.__version__,
        "threshold": 0,
        "std_ddof": 0,
        **{key: summarize(folds) for key, folds in splits.items()},
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    args = parser.parse_args()
    report = evaluate()
    args.output.write_text(
        json.dumps(report, allow_nan=False, separators=(",", ":")) + "\n",
        encoding="utf-8",
    )
    print(args.output)


if __name__ == "__main__":
    main()
