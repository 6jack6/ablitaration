import unittest

import numpy as np

from detector import normalization as n


class NormalizationTests(unittest.TestCase):
    def test_layer_norm(self):
        x = np.array([[3., 3.], [1., 5.], [1., 1.002]])
        expected = np.array([[0., 0.], [-2., 2.] / np.sqrt(4 + 1e-5),
                             [-0.001, 0.001] / np.sqrt(1e-6 + 1e-5)])
        np.testing.assert_allclose(n.layer_norm(x), expected)
        np.testing.assert_array_equal(n.layer_norm(x)[1:], n.layer_norm(x[1:]))

    def test_splits_and_independent_test_rows(self):
        rows = n.dataset()
        self.assertEqual(len(rows), 110)
        self.assertEqual(sum(r["variant"] == "O" for r in rows), 5)
        self.assertEqual(sum(r["variant"] == "P" for r in rows), 15)
        seen = {"lofo": [], "strict": []}
        for name, tr, te in n.base.folds(rows):
            split = name.split(":")[0]
            if split not in seen:
                continue
            n.base.assert_disjoint(name, tr, te)
            seen[split].extend(r["sha256"] for r in te)
            if name == "lofo:llama":
                original = dict(n.scores(name, tr, te))
                altered = te[:-1] + [dict(te[-1], d1=dict(te[-1]["d1"], zero_frac=0.99),
                                          d2={"norm": 100., "zhao": 0.01})]
                for key, score in n.scores(name, tr, altered):
                    np.testing.assert_array_equal(score[:-1], original[key][:-1])
                with self.assertRaises(ValueError):
                    list(n.scores(name, tr, [dict(te[0], sha256=tr[0]["sha256"])] + te[1:]))
        for hashes in seen.values():
            self.assertCountEqual(hashes, [r["sha256"] for r in rows])

    def test_d3_features_and_metrics(self):
        rows = n.dataset()
        combined, _ = n.base.feature_matrix(n.with_d3(rows), "d3")
        self.assertEqual(combined.shape, (110, 10))
        expected = np.hstack([n.base.feature_matrix(rows, k)[0] for k in ("d1", "d2")])
        np.testing.assert_array_equal(combined, expected)
        variants = np.array(["A", "S", "O", "P", "RA_low", "RS_high"])
        row = n.metrics(variants, np.array([1., -1., 2., 0., 0.5, -2.]))
        self.assertEqual((row["fp_O"], row["fp_P"], row["fp_R"]), (1, 1, 1))
        self.assertEqual(row["projection_roc_auc"], 0.75)

    def test_bracket_replay(self):
        report = n.evaluate()
        for split, folds, d1, d2 in (
            ("lofo", 5, (0.63125, 0.5895833333333333, 23, 47), (0.6270833333333333, 0.625, 30, 60)),
            ("strict", 15, (0.6344444444444445, 0.5722222222222222, 23, 50),
             (0.6222222222222222, 0.6222222222222222, 30, 60)),
        ):
            result = report[split]
            self.assertEqual(result["n_folds"], folds)
            self.assertEqual(set(result["by_family"]), set(n.FAMILIES))
            for block, expected in (("d1", d1), ("d2", d2)):
                baseline = result["macro"][block + "_standard"]
                np.testing.assert_allclose([baseline[k] for k in ("roc_auc", "balanced_accuracy", "tp", "fp")],
                                           expected, atol=1e-12, rtol=0)
            for block in ("d1", "d2", "d3"):
                for suffix in ("_standard", "_ln", "_standard_ln"):
                    key = block + suffix
                    for family in result["by_family"].values():
                        row = family[key]
                        self.assertEqual(row["tp"] + row["fn"], 6)
                        self.assertEqual(row["fp"] + row["tn"], 16)
                        self.assertEqual(row["fp"], row["fp_O"] + row["fp_P"] + row["fp_R"])
                        self.assertTrue(np.isfinite(list(row.values())).all())
