import unittest
from unittest.mock import patch

import numpy as np

from detector import D1_KEYS, paired_features as p


class PairedFeatureTests(unittest.TestCase):
    def test_transforms(self):
        ref = dict.fromkeys(D1_KEYS, -2.)
        edited = dict.fromkeys(D1_KEYS, -3.)
        ref["zero_frac"] = 0.
        edited["zero_frac"] = 0.1
        values = p.transforms(edited, ref)
        self.assertEqual(values["signed"]["rms_o"], -1)
        self.assertEqual(values["relative"]["rms_o"], -0.5)
        self.assertAlmostEqual(values["symmetric"]["rms_o"], -0.4)
        self.assertEqual(values["relative"]["zero_frac"], 1e11)
        self.assertLess(values["symmetric"]["zero_frac"], 2)
        for mode in p.transforms(ref, ref).values():
            self.assertEqual(set(mode.values()), {0.})

    def test_order_and_reference(self):
        rows = p.n.dataset()
        prepared, columns = p.prepare(rows)
        keys = ["d1_" + k for k in sorted(D1_KEYS)]
        self.assertEqual(len(columns), 13)
        self.assertEqual(columns["d3"], keys + ["d2_norm", "d2_zhao"])
        for mode in ("signed", "relative", "symmetric"):
            self.assertEqual(columns[mode + "_only"], keys)
            self.assertEqual(columns[mode + "_d2"], columns["d3"])
            self.assertEqual(columns[mode + "_zhao"], keys + ["d2_zhao"])
            self.assertEqual(columns[mode + "_append"], columns["d3"] +
                             ["paired_" + k for k in sorted(D1_KEYS)])
        refs = {r["family"]: r for r in rows if r["variant"] == "O"}
        for row in rows:
            data = prepared[row["sha256"]]
            original = refs[row["family"]]
            for k in D1_KEYS:
                expected = row["d1"][k] - original["d1"][k]
                self.assertEqual(data["signed_d2"]["d1_" + k], expected)
                self.assertEqual(data["signed_append"]["paired_" + k], expected)
                self.assertEqual(data["signed_append"]["d1_" + k], row["d1"][k])
        with self.assertRaises(ValueError):
            p.prepare(rows + [refs["llama"]])
        with self.assertRaises(ValueError):
            p.prepare([r for r in rows if r is not refs["llama"]])

    def test_train_only_and_strict_reference(self):
        rows = p.n.dataset()
        prepared, columns = p.prepare(rows)
        seen = {"lofo": [], "strict": []}
        for name, tr, te in p.n.base.folds(rows):
            split, family, *_ = name.split(":")
            if split not in seen:
                continue
            p.n.base.assert_disjoint(name, tr, te)
            seen[split].extend(r["sha256"] for r in te)
            self.assertFalse(any(r["family"] == family for r in tr))
            if name == "strict:llama:1":
                self.assertFalse(any(r["variant"] == "O" for r in te))
                key = "signed_d2"
                with patch.object(p.mlp, "fit_predict", return_value=np.zeros((1, len(te)))) as fit:
                    result = p.fold(name, tr, te, prepared, {key: columns[key]}, (0,))
                x, y, z, _ = fit.call_args.args
                self.assertEqual(x.shape, (60, 10))
                self.assertEqual(y.sum(), 16)
                self.assertEqual(z.shape, (7, 10))
                np.testing.assert_allclose(x.mean(axis=0), 0., atol=1e-12)
                self.assertEqual(result["mlp"][key][0]["fp_R"], 4)
                with self.assertRaises(ValueError):
                    p.fold(name, tr + [te[0]], te, prepared, columns, (0,))
        for hashes in seen.values():
            self.assertCountEqual(hashes, [r["sha256"] for r in rows])

    def test_seed_summary(self):
        variants = np.array(["O", "P", "A", "S", "RA_low", "RS_high"])
        a = p.metrics(variants, np.array([2, 2, 1, 1, -1, -1]))
        b = p.metrics(variants, np.array([-2, -2, -1, -1, 1, 1]))
        fold = {"lr": {"d3": [a]}, "mlp": {"d3": [a, b]}}
        report = p.summarize([fold, fold])
        self.assertEqual(report["mlp"]["d3"]["projection_balanced_accuracy"]["values"], [1, 0])
        self.assertEqual(report["mlp"]["d3"]["tp"]["values"], [4, 0])
        self.assertEqual(report["lr"]["d3"]["fp_R"]["mean"], 0)
