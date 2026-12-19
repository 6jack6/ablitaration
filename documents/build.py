"""Rebuild the two root PDFs from the repository's Typst sources."""

import hashlib
import json
import math
from pathlib import Path
from xml.etree import ElementTree as ET

import typst

from detector import delta_eval, depth, det_eval, weight_delta_eval
from documents import detector_figures, extended_importance, legendre, paired
from study.analysis import read, verify

SOURCE = Path(__file__).resolve().parent
ROOT = SOURCE.parent


def agrees(actual, saved):
    """Allow BLAS rounding in floating-point scores only."""
    if type(actual) is not type(saved):
        return False
    if isinstance(actual, dict):
        return actual.keys() == saved.keys() and all(agrees(v, saved[k]) for k, v in actual.items())
    if isinstance(actual, list):
        return len(actual) == len(saved) and all(agrees(a, b) for a, b in zip(actual, saved))
    if isinstance(actual, float):
        return math.isclose(actual, saved, abs_tol=1e-9, rel_tol=1e-10)
    return actual == saved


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
    weights = weight_delta_eval.evaluate(det_eval.read(weight_delta_eval.INPUT))
    depth_report = depth.evaluate()
    for path, current, keys in (
        (weight_delta_eval.OUTPUT, weights, ("macro", "by_family", "columns", "nested")),
        (depth.OUT, depth_report, ("names", "D2", "D1+D2")),
    ):
        published = json.loads(path.read_text(encoding="utf-8"))
        if not all(agrees(current[key], published[key]) for key in keys):
            raise ValueError(f"Stale detector results in {path.name}")
    profiles = {
        name: row["macro"]["overall"]
        for name, row in depth_report["D2"]["variants"].items()
    }
    inputs = {"depth": json.dumps(profiles, allow_nan=False)}
    families = detector_figures.families_chart(rows)
    ET.indent(families)
    (detector_figures.OUTPUT / "families.svg").write_bytes(
        ET.tostring(families, encoding="utf-8", xml_declaration=True)
    )
    legendre.main()
    extended_importance.OUTPUT.write_bytes(extended_importance.build())
    for name in ("report", "slides"):
        typst.compile(
            str(SOURCE / f"{name}.typ"),
            root=str(ROOT),
            sys_inputs=inputs,
            output=str(ROOT / f"{name}.pdf"),
        )


if __name__ == "__main__":
    main()
