import json
import unittest

from detector import bracket_eval as b
from tests.test_det_eval import digest, fixture


def synthetic():
    pilot = fixture()
    controls = []
    for r in pilot:
        if r["variant"] in ("RA", "RS"):
            for side, norm in (("low", 0.5), ("high", 1.5)):
                controls.append(dict(r, variant=r["variant"] + "_" + side,
                                     sha256=digest(r["sha256"] + side),
                                     d2=dict(r["d2"], norm=norm)))
    return pilot, controls


class BracketTests(unittest.TestCase):
    def test_invalid_inputs(self):
        pilot, controls = synthetic()
        for patch in (
            {"sha256": "bad"}, {"sha256": pilot[0]["sha256"]},
            {"sha256": controls[-1]["sha256"]}, {"family": "qwen"},
            {"series": 1}, {"series": 3}, {"variant": "RS_low"},
            {"variant": "RA"}, {"d1": dict(controls[0]["d1"], zero_frac=float("nan"))},
            {"d2": {"norm": 0.5, "zhao": float("inf")}},
        ):
            with self.subTest(patch=patch), self.assertRaises(ValueError):
                b.validate(pilot, [dict(controls[0], **patch)] + controls[1:])
        with self.assertRaises(ValueError):
            b.validate(pilot, controls[:-1])

    def test_matching_requires_strict_bounds_for_each_target(self):
        pilot, controls = synthetic()
        for r in pilot:
            if (r["family"], r["variant"], r["series"]) == ("granite", "S", 2):
                for norm in (0.4, 0.5, 1.5, 1.6):
                    r["d2"]["norm"] = norm
                    with self.assertRaisesRegex(ValueError, "granite/S/2"):
                        b.validate(pilot, controls)

    def test_replay(self):
        pilot, controls = synthetic()
        report = b.evaluate(pilot, controls)
        json.dumps(report, allow_nan=False)
        index = {r["sha256"]: r for r in pilot + controls}
        old = {"RA", "RS"}
        low = {"RA_low", "RS_low"}
        high = {"RA_high", "RS_high"}
        for mode, projections in (
            ("old", old), ("low", low), ("high", high), ("bracket", low | high),
            ("expanded", old | low | high), ("frozen", low | high),
        ):
            variants = projections | {"A", "S", "O", "P"}
            for split, n in (("lofo", 5), ("strict", 15)):
                result = report[mode][split]
                self.assertEqual(len(result["folds"]), n)
                seen = set()
                for f in result["folds"]:
                    family, series = f["family"], f["series"]
                    train_variants = old | {"O", "P", "A", "S"} if mode == "frozen" else variants
                    expected_train = {h for h, r in index.items() if r["family"] != family
                                      and r["variant"] in train_variants and r["series"] != series}
                    expected_test = {h for h, r in index.items() if r["family"] == family
                                     and r["variant"] in variants and (series is None
                                     or r["series"] == series or (series == 0 and r["variant"] == "O"))}
                    self.assertEqual(f["train_sha256s"], sorted(expected_train))
                    self.assertCountEqual(f["test_sha256s"], expected_test)
                    self.assertTrue(seen.isdisjoint(expected_test))
                    seen.update(expected_test)
                    if mode == "frozen":
                        self.assertEqual(f["thresholds"], next(
                            ref["thresholds"] for ref in report["old"][split]["folds"]
                            if (ref["family"], ref["series"]) == (family, series)))
                self.assertEqual(seen, {h for h, r in index.items() if r["variant"] in variants})
                macro = result["macro"]
                self.assertEqual(len(macro["overall"]), 5)
                for method, counts in result["fp_by_variant"].items():
                    self.assertEqual(set(counts), variants - {"A", "S"})
                    for v, count in counts.items():
                        self.assertEqual(count["n"], 5 if v == "O" else 15)
                    self.assertEqual(sum(c["fp"] for c in counts.values()), macro["overall"][method]["fp"])
                d1 = macro["overall"]["d1_lr"]
                self.assertEqual((d1["tp"], d1["fp"], d1["tn"], d1["fn"]), (30, 0, len(seen)-30, 0))
                self.assertEqual((d1["balanced_accuracy"], d1["ap"]), (1, 1))
                if split == "lofo":
                    self.assertAlmostEqual(d1["prevalence"], 30 / len(seen))
                if mode in ("bracket", "frozen", "expanded"):
                    for suffix, auc in (("_low", 1), ("_high", 0)):
                        norm = macro["S_vs_RS" + suffix]["d2_norm"]
                        self.assertEqual(norm["roc_auc"], auc)
                        self.assertEqual(norm["tp"], 15)
                        self.assertEqual(norm["fp"], 0 if suffix == "_low" else 15)
                    self.assertEqual(macro["overall"]["d2_norm"]["fp"], 30)

    def test_original_pilot_parity(self):
        pilot, _ = b.base.load_features(b.RESULTS / "detector.jsonl")
        self.assertEqual(len(pilot), 80)
        result = b.run(pilot, pilot)
        for split in ("lofo", "strict"):
            reference = [b.base.fold(name, tr, te) for name, tr, te in b.base.folds(pilot)
                         if name.startswith(split + ":")]
            for actual, ref in zip(result[split]["folds"], reference, strict=True):
                self.assertEqual(actual["train_sha256s"], ref["train_sha256s"])
                self.assertEqual(actual["test_sha256s"], [r["sha256"] for r in ref["individual_scores"]])
                for method, cut in actual["thresholds"].items():
                    self.assertEqual(cut, ref[method]["threshold"])
                    self.assertEqual(actual["scores"][method],
                                     [r["scores"][method]["score"] for r in ref["individual_scores"]])
                    for group, methods in actual["groups"].items():
                        orig = ref[method] if group == "overall" else ref[method]["contrasts"][group]
                        row = methods[method]
                        self.assertEqual(row["roc_auc"], orig["auroc"])
                        self.assertEqual(row["ap"], orig["ap"])
                        self.assertEqual([row[k] for k in ("tn", "fp", "fn", "tp")],
                                         orig["confusion_tn_fp_fn_tp"])
