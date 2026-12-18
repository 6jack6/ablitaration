"""Rebuild the two root PDFs from the repository's Typst sources."""

import hashlib
import json
from pathlib import Path

import typst

from detector import bracket_eval, normalization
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
    rows = normalization.dataset()
    results = bracket_eval.run(rows, rows)
    scaling = normalization.evaluate()
    if len(rows) != 110 or scaling["n"] != len(rows):
        raise ValueError("Expected 110 checkpoints")
    for split, count in (("lofo", 5), ("strict", 15)):
        if len(results[split]["folds"]) != count or scaling[split]["n_folds"] != count:
            raise ValueError(f"Unexpected fold count in {split}")
        for block in ("d1", "d2"):
            baseline = results[split]["macro"]["overall"][block + "_lr"]
            scaled = scaling[split]["macro"][block + "_standard"]
            baseline = dict(baseline)
            baseline["projection_roc_auc"] = results[split]["macro"]["A_S_vs_all_R"][block + "_lr"]["roc_auc"]
            errors = results[split]["fp_by_variant"][block + "_lr"]
            baseline["fp_O"] = errors["O"]["fp"]
            baseline["fp_P"] = errors["P"]["fp"]
            baseline["fp_R"] = baseline["fp"] - baseline["fp_O"] - baseline["fp_P"]
            if any(abs(baseline[key] - value) > 1e-10 for key, value in scaled.items()):
                raise ValueError(f"Inconsistent baseline in {split} for {block}")
    inputs = {
        "bracket": json.dumps(results, allow_nan=False),
        "scaling": json.dumps(scaling, allow_nan=False),
    }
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
