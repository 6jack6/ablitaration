"""Rebuild the two root PDFs from the repository's Typst sources."""

import hashlib
import json
from pathlib import Path

import typst

from detector.det_eval import evaluate, load_features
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
    report = evaluate(*load_features(features))
    detector_figures.main()
    for name in ("report", "slides"):
        typst.compile(
            str(SOURCE / f"{name}.typ"),
            root=str(ROOT),
            sys_inputs={"pilot": json.dumps(report, allow_nan=False)},
            output=str(ROOT / f"{name}.pdf"),
        )


if __name__ == "__main__":
    main()
