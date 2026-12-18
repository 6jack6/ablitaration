"""Rebuild the two root PDFs from the repository's Typst sources."""

import hashlib
import json
from pathlib import Path

import numpy as np
import typst

from detector import det_eval, fast_eval, paired_features
from documents import detector_figures, paired
from study.analysis import read, verify

SOURCE = Path(__file__).resolve().parent
ROOT = SOURCE.parent


def main():
    list(verify())
    pairs = read("paired.csv")
    if paired.calculate(pairs) != pairs:
        raise ValueError("Stale paired statistics for the appendices")
    features = ROOT / "results/detector.jsonl"
    if hashlib.sha256(features.read_bytes()).hexdigest() != (
        "abefede35186966c4d54a727c3dee549fe0ea746223a77046a0ee933fef87784"
    ):
        raise ValueError("Detector features changed. Review the reported results before rebuilding.")
    controls = ROOT / "results/bracket.jsonl"
    if hashlib.sha256(controls.read_bytes()).hexdigest() != (
        "cc81ef447cd75c96eb1288e94682b6dc54bff5a36123b56150b2a7bad8d762d6"
    ):
        raise ValueError("Bracket controls changed. Review the reported results before rebuilding.")
    rows = detector_figures.load_rows()
    prepared, _ = paired_features.prepare(rows)
    folds = [(tr, te) for name, tr, te in det_eval.folds(rows) if name.startswith("lofo:")]
    if len(folds) != 5 or any((len(tr), len(te)) != (88, 22) for tr, te in folds):
        raise ValueError("Expected five LOFO folds of 88/22 checkpoints")
    saved = json.loads((ROOT / "results/paired_features.json").read_text())["lofo"]["lr"]
    results = {}
    for block in ("d3", "signed_d2"):
        metrics = []
        for train, test in folds:
            tr = [prepared[r["sha256"]] for r in train]
            te = [prepared[r["sha256"]] for r in test]
            scores = det_eval.lr(tr, te, block)
            metrics.append(fast_eval.metrics(np.array([r["variant"] for r in test]), scores, 0.0))
        results[block] = {
            k: sum(m[k] for m in metrics) if k in fast_eval.COUNTS else float(np.mean([m[k] for m in metrics]))
            for k in saved[block]
        }
        if any(abs(v - saved[block][k]["mean"]) > 1e-10 for k, v in results[block].items()):
            raise ValueError(f"Stale LOFO metrics for {block}")
    inputs = {"lofo": json.dumps(results, allow_nan=False)}
    detector_figures.main()
    for name in ("report", "slides"):
        typst.compile(
            str(SOURCE / f"{name}.typ"),
            root=str(ROOT),
            sys_inputs=inputs,
            output=str(ROOT / f"{name}.pdf"),
        )


if __name__ == "__main__":
    main()
