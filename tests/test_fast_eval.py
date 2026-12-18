import json
import unittest
from unittest.mock import patch

import numpy as np
from sklearn.metrics import balanced_accuracy_score, roc_auc_score

from detector import fast_eval as f


def synthetic(rows):
    return [dict(r, d1={"new": i + 1.}, d2={"geom_a": i % 4, "align_b": i % 3, "other": 2.})
            for i, r in enumerate(rows)]


class FastEvalTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.rows = f.n.dataset()
        cls.extra = synthetic(cls.rows)

    def test_extra_join(self):
        data, columns = f.prepare(self.rows, self.extra[::-1])
        self.assertEqual(len(columns), 11)
        self.assertEqual(columns["geom"], ["geom_a"])
        self.assertEqual(columns["align"], ["align_b"])
        self.assertEqual(len(columns["extra_d2"]), 3)
        self.assertEqual(len(columns["combined_d1"]), 9)
        self.assertEqual(len(columns["signed_d2_extra"]), 13)
        self.assertEqual(len(columns["signed_d2_extra_delta"]), 14)
        orig = {r["family"]: r["d1"]["new"] for r in self.extra if r["variant"] == "O"}
        for r in self.extra:
            row = data[r["sha256"]]
            self.assertEqual(row["extra_d1"], r["d1"])
            self.assertEqual(row["signed_d2_extra_delta"]["delta_new"], r["d1"]["new"] - orig[r["family"]])
        with self.assertRaises(ValueError):
            f.prepare(self.rows, self.extra[:-1])
        for change in ({"family": "bad"}, {"variant": "bad"}, {"series": True},
                       {"sha256": "a" * 64}, {"sha256": self.extra[-1]["sha256"]},
                       {"d1": {"new": float("nan")}}, {"d2": {"align_a": 1}},
                       {"d1": {"bad": 1}}, {"metadata": 1}):
            with self.subTest(change=change), self.assertRaises(ValueError):
                f.prepare(self.rows, [dict(self.extra[0], **change)] + self.extra[1:])

    def test_threshold_ties_and_macro(self):
        y = np.array([False, True])
        self.assertEqual(f.best_threshold([(y, np.array([0., 0.]))]), 0.)
        self.assertEqual(f.best_threshold([(y, np.array([-2., -1.]))]), -1.)
        self.assertEqual(f.best_threshold([(y, np.array([1., 2.]))]), np.nextafter(1., np.inf))
        groups = [(y, np.array([1., 2.])), (y, np.array([-1., 2.])),
                  (np.tile(y, 8), np.tile([-1., 0.5], 8))]
        cuts = [-2., -1., 0., 0.5, 1., 1.5, 2., 3.]
        def objective(t):
            return np.mean([balanced_accuracy_score(labels, scores >= t) for labels, scores in groups])
        self.assertAlmostEqual(objective(f.best_threshold(groups)), max(map(objective, cuts)))
        groups.append((y, np.array([1., 1.])))
        self.assertEqual(f.inner_auc(groups), np.mean([roc_auc_score(a, b) for a, b in groups]))

    def test_selection_ties(self):
        labels = np.array([False, True])
        columns = {"small": ["x"], "b": ["x", "y"], "a": ["x", "z"], "wide": list("xyz")}
        def held(train, block):
            return [(labels, np.array([1., 0.] if block == "small" else [0., 1.]))] * 4
        with patch.object(f, "inner_oof", side_effect=held):
            _, _, selected = f.fit_selection([], columns)
        self.assertEqual(selected, "a")

    def test_nested_no_outer_access(self):
        data, columns = f.prepare(self.rows, self.extra)
        name, train, test = next(v for v in f.base.folds(self.rows) if v[0] == "strict:llama:1")
        allowed = {r["sha256"] for r in train}
        with patch.object(f.base, "lr", wraps=f.base.lr) as lr:
            actual = f.fold(name, train, test, data, columns)
        self.assertEqual(lr.call_count, 55)
        for call in lr.call_args_list[:44]:
            inner, held, _ = call.args
            self.assertEqual({r["sha256"] for r in inner + held}, allowed)
            self.assertFalse({r["family"] for r in inner} & {r["family"] for r in held})
            self.assertTrue(all(r["series"] != 1 for r in inner + held))
        # Change only test labels. Neither selection nor thresholding may see them.
        altered = [dict(r, variant="RA_low" if r["variant"] in ("A", "S") else "A") for r in test]
        other = f.fold(name, train, altered, data, columns)
        for field in ("selected", "thresholds", "inner_roc_auc", "scores"):
            self.assertEqual(actual[field], other[field])
        self.assertNotEqual(actual["metrics"], other["metrics"])

    def test_replay(self):
        report = f.evaluate(self.extra)
        json.dumps(report, allow_nan=False)
        reference = json.loads(f.paired.OUTPUT.read_text())
        baseline = f.n.evaluate()
        for split, size in (("lofo", 5), ("strict", 15)):
            result = report[split]
            self.assertEqual(result["n_folds"], size)
            self.assertEqual(set(result["macro"]), set(f.BASE + f.EXTRA) | {"nested_pick"})
            self.assertCountEqual([h for fold in result["folds"] for h in fold["test_sha256s"]],
                                  [r["sha256"] for r in self.rows])
            for fold in result["folds"]:
                pick = min(report["columns"], key=lambda k: (-fold["inner_roc_auc"][k],
                                                            len(report["columns"][k]), k))
                self.assertEqual(fold["selected"], pick)
                for field in ("scores", "thresholds", "metrics"):
                    self.assertEqual(fold[field]["nested_pick"], fold[field][pick])
            for key, modes in result["macro"].items():
                for metric in ("roc_auc", "ap", "projection_roc_auc", "projection_ap"):
                    self.assertEqual(modes["zero"][metric], modes["calibrated"][metric])
                for m in modes.values():
                    self.assertEqual(m["tp"] + m["fn"], 30)
                    self.assertEqual(m["fp"] + m["tn"], 80)
                    self.assertEqual(m["fp"], m["fp_O"] + m["fp_P"] + m["fp_R"])
                if key in ("signed_d2", "symmetric_d2"):
                    for metric, value in reference[split]["lr"][key].items():
                        self.assertAlmostEqual(modes["zero"][metric], value["mean"])
                if key in ("d1", "d2"):
                    for metric, value in baseline[split]["macro"][key + "_standard"].items():
                        self.assertAlmostEqual(modes["zero"][metric], value)

    def test_no_extra_has_no_selection(self):
        data, columns = f.prepare(self.rows)
        self.assertEqual(tuple(columns), f.BASE)
        fold = f.fold(*next(f.base.folds(self.rows)), data, columns)
        self.assertNotIn("selected", fold)
        self.assertNotIn("nested_pick", fold["scores"])

    def test_positive_pairs(self):
        _, by_family = f.base.load_features(f.bracket.RESULTS / "detector.jsonl")
        checks = [r for group in by_family.values() for r in group]
        real = synthetic(checks)[::-1]
        with self.assertRaisesRegex(ValueError, "requires"):
            f.evaluate(real=real)
        data, columns = f.prepare(self.rows, self.extra)
        lofo = []
        for name, train, test in f.base.folds(self.rows):
            if name in ("lofo:llama", "lofo:qwen"):
                lofo.append(f.fold(name, train, test, data, columns))
        with patch.object(f.base, "lr", wraps=f.base.lr) as lr:
            report = f.historical(self.rows, self.extra, real, data, columns, lofo)
        self.assertEqual(lr.call_count, 22)
        for call in lr.call_args_list:
            tr, te, _ = call.args
            family = te[0]["family"]
            self.assertEqual(len(tr), 88)
            self.assertEqual({r["series"] for r in te}, {3})
            self.assertTrue(all(r["series"] != 3 and r["family"] != family for r in tr))
            f.base.assert_disjoint("historical:" + family, tr, te)
            ref = next(r for r in self.rows if r["variant"] == "O" and r["family"] == family)
            for row in te:
                expected = row["d1"]["rms_o"] - ref["d1"]["rms_o"]
                self.assertEqual(row["signed_d2"]["d1_rms_o"], expected)
        self.assertEqual(set(report), {"llama", "qwen"})
        for fold in lofo:
            pairs = report[fold["family"]]
            self.assertEqual(set(pairs), {"A", "S"})
            for predictions in pairs.values():
                self.assertEqual(set(predictions), set(columns) | {"nested_pick"})
                self.assertEqual(predictions["nested_pick"], predictions[fold["selected"]])
                for block, pred in predictions.items():
                    self.assertEqual(set(pred), {"score", "zero", "calibrated"})
                    self.assertEqual(pred["zero"], int(pred["score"] >= 0))
                    self.assertEqual(pred["calibrated"], int(pred["score"] >= fold["thresholds"][block]))
        for invalid in (real[:-1], [self.extra[0]] + real[1:],
                        [dict(r, d1={"other": 1.}) for r in real]):
            with self.assertRaises(ValueError):
                f.historical(self.rows, self.extra, invalid, data, columns, lofo)
