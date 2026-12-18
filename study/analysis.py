"""Statistics for matched binary outcomes. All differences are in points."""

import csv
from math import comb, sqrt
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def read(name):
    with (ROOT / "results" / name).open(encoding="utf-8") as stream:
        return list(csv.DictReader(stream))


def paired(n, lost, gained):
    changes = lost + gained
    if min(lost, gained) < 0 or changes > n or n < 2:
        raise ValueError("invalid matched counts")
    mean = (gained - lost) / n
    radius = 1.96 * sqrt((changes / n - mean**2) / (n - 1))
    tail = sum(comb(changes, i) for i in range(min(lost, gained) + 1))
    p = min(1.0, 2 * tail / 2**changes)
    return 100 * mean, 100 * (mean - radius), 100 * (mean + radius), p


def holm(values):
    result = [0.0] * len(values)
    bound = 0.0
    for rank, i in enumerate(sorted(range(len(values)), key=values.__getitem__)):
        bound = max(bound, values[i] * (len(values) - rank))
        result[i] = min(1.0, bound)
    return result


def verify():
    sizes = {
        "RR": 500,
        "MMLU acc": 14042,
        "GSM8K strict": 1319,
        "GSM8K flexible": 1319,
        "IFEval prompt strict": 541,
    }
    scores = {}
    for row in read("scores.csv"):
        model, method, metric = (row[k] for k in ("model", "method", "metric"))
        key = model, method, metric
        value, n = float(row["value_pct"]), int(row["n"])
        count = value * n / 100
        if (
            key in scores
            or sizes[metric] != n
            or not 0 <= value <= 100
            or abs(count - round(count)) > 1e-7
        ):
            raise ValueError(key)
        scores[key] = value
        delta = value - scores[model, "Original", metric]
        if abs(delta - float(row["delta_vs_original_pp"])) > 1e-7:
            raise ValueError(key)
        if metric == "RR":
            if not 0 <= int(row["source_truncated"]) <= n:
                raise ValueError(key)
        elif method != "Original":
            lo, hi = float(row["ci_low_pp"]), float(row["ci_high_pp"])
            if (
                int(row["paired_n"]) != n
                or not lo <= delta <= hi
                or abs(lo + hi - 2 * delta) > 1e-7
            ):
                raise ValueError(key)
    if len(scores) != 51:
        raise ValueError("incomplete score table")
    for row in read("pairs.csv"):
        model, variant, metric = (row[k] for k in ("model", "variant", "metric"))
        d, low, high, p = paired(*(int(row[k]) for k in ("n", "lost", "gained")))
        if metric in sizes:
            expected = (
                scores[model, variant, metric] - scores[model, "Original", metric]
            )
            if abs(expected - d) > 1e-7:
                raise ValueError(row)
        yield model, variant, metric, d, low, high, p
