"""Check appendix aggregates or regenerate derived columns with python -m documents.paired --write."""

import argparse
import csv

from study.analysis import ROOT, holm, paired, read

PICKS = {"llama": "best50", "qwen": "best75"}
COUNTS = ("n", "lost", "gained")
FIELDS = ("model", "baseline", "variant", "metric", *COUNTS, "delta", "low", "high", "p", "holm")


def calculate(rows):
    """Use matched counts from the server, checking margins against published scores."""
    scores = {(r["model"], r["method"], r["metric"]): r for r in read("scores.csv")}
    expected = {(m, "Original", v, t) for m, v, t in scores if v != "Original"}
    expected.update((m, "Full V2", v, t) for m, v, t in scores if v == PICKS[m])
    known = {(r["model"], r["variant"], r["metric"]): r for r in read("pairs.csv")}
    output, family = [], []
    for row in rows:
        m, b, v, t = key = tuple(row[k] for k in FIELDS[:4])
        if key not in expected:
            raise ValueError(f"Unexpected or repeated contrast {key}")
        expected.remove(key)
        n, lost, gained = counts = tuple(int(row[k]) for k in COUNTS)
        base, target = scores[m, b, t], scores[m, v, t]
        if n != int(base["n"]) or n != int(target["n"]):
            raise ValueError(f"Sample size mismatch {key}")
        positives = round(float(base["value_pct"]) * n / 100)
        delta, low, high, p = paired(*counts)
        if lost > positives or gained > n - positives or abs(
            float(target["value_pct"]) - float(base["value_pct"]) - delta
        ) > 1e-8:
            raise ValueError(f"Incompatible margins {key}")
        if b == "Original":
            ref = known.get((m, v, t))
            if ref and counts != tuple(int(ref[k]) for k in COUNTS):
                raise ValueError(f"Transition mismatch {key}")
        result = dict(zip(FIELDS, (*key, *counts, delta, low, high, p, ""), strict=True))
        output.append(result)
        if v in ("Full V1", "Full V2", PICKS[m]):
            family.append(result)
    if expected or len(family) != 40:
        raise ValueError(f"Incomplete contrasts {expected}")
    for row, adj in zip(family, holm([r["p"] for r in family]), strict=True):
        row["holm"] = adj
    return [{k: str(v) for k, v in row.items()} for row in output]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--write", action="store_true")
    rows = read("paired.csv")
    result = calculate(rows)
    if parser.parse_args().write:
        with (ROOT / "results/paired.csv").open("w", encoding="utf-8", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=FIELDS, lineterminator="\n")
            writer.writeheader()
            writer.writerows(result)
    elif rows != result:
        raise ValueError("Stale derived columns in results/paired.csv")


if __name__ == "__main__":
    main()
