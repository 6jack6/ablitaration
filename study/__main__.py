"""CPU reproduction of aggregate results and paired tests."""

import argparse

from study.analysis import holm, verify


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--quality",
        action="store_true",
        help="six primary comparisons with Holm correction",
    )
    args = parser.parse_args()
    rows = list(verify())
    if args.quality:
        rows = [r for r in rows if r[2] not in {"RR", "harmful", "unharmful"}]
    corrected = holm([r[-1] for r in rows]) if args.quality else [""] * len(rows)
    print("model,variant,metric,delta_pp,wald_low,wald_high,exact_p,holm_p")
    for (model, variant, metric, d, lo, hi, p), adj in zip(rows, corrected):
        print(f"{model},{variant},{metric},{d:.3f},{lo:.3f},{hi:.3f},{p:.5g},{adj}")


if __name__ == "__main__":
    main()
