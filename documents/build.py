"""Rebuild the two root PDFs from the repository's Typst sources."""

import hashlib
import json
from pathlib import Path

import typst

from detector import delta_eval, det_eval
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
    if hashlib.sha256(delta_eval.INPUT.read_bytes()).hexdigest() != (
        "49605d28aeb18882216cee35b17391161dfa69f5d2ee987985bcf8a8616fd0e3"
    ):
        raise ValueError("Delta features changed. Review the text and figures before rebuilding.")
    rows = detector_figures.load_rows()
    prepared, _ = delta_eval.prepare(rows, det_eval.read(delta_eval.INPUT))
    folds = {}
    for name, train, test in det_eval.folds(rows):
        if not name.startswith("lofo:"):
            continue
        if (len(train), len(test)) != (88, 22):
            raise ValueError(f"Unexpected LOFO sample sizes in {name}")
        folds[name.split(":")[1]], _ = delta_eval.fold(name, train, test, prepared)
    saved = json.loads(delta_eval.OUTPUT.read_text(encoding="utf-8"))["lofo"]
    if len(folds) != 5 or set(folds) != set(saved["by_family"]):
        raise ValueError("Expected five held-out families")
    macro = delta_eval.summarize(list(folds.values()))
    if macro != saved["macro"] or folds != saved["by_family"]:
        raise ValueError("Stale LOFO summary")
    inputs = {"detector": json.dumps(macro["overall"], allow_nan=False)}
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
