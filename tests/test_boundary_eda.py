import unittest
from collections import Counter

import numpy as np
from sklearn.metrics import balanced_accuracy_score, roc_auc_score

from documents import boundary_eda as eda


class BoundaryTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.report = eda.evaluate()

    def test_folds(self):
        families = self.report["families"]
        self.assertEqual(set(families), set(eda.ev.FAMILIES))
        ids = set()
        for fold in families.values():
            self.assertEqual((fold["train_n"], fold["test_n"]), (88, 22))
            points = fold["points"]
            ids.update(p["id"] for p in points)
            self.assertEqual(
                Counter(p["group"] for p in points),
                {"A": 3, "S": 3, "R": 12, "O": 1, "P": 3},
            )
            truth = np.array([p["group"] in ("A", "S") for p in points])
            mask = np.array([p["group"] not in ("O", "P") for p in points])
            for key in ("section", "full"):
                scores = np.array([p[key] for p in points])
                self.assertAlmostEqual(
                    roc_auc_score(truth, scores), fold[key]["roc_auc"]
                )
                self.assertAlmostEqual(
                    balanced_accuracy_score(truth, scores >= 0),
                    fold[key]["balanced_accuracy"],
                )
            self.assertEqual(
                eda.metrics(truth[mask], scores[mask]),
                fold["sensitivity"]["original"]["projections"],
            )
            for group in fold["classes"].values():
                self.assertAlmostEqual(
                    sum(group["score_contributions"].values()), group["mean_shift"]
                )
            self.assertEqual(fold["curve"][-1]["changes"], 0)
            self.assertAlmostEqual(fold["curve"][-1]["direction_squared"], 1)
            self.assertAlmostEqual(fold["curve"][-1]["train_variance"], 1)
            self.assertFalse(
                any(
                    row["changes"]
                    for row in fold["curve"][fold["stable_exact_k"] - 1 :]
                )
            )
        self.assertEqual(len(ids), 110)
        self.assertEqual(families["llama"]["section"]["changes"], 12)
        self.assertEqual(sum(f["section"]["changes"] for f in families.values()), 56)
        self.assertEqual(self.report["displaced_markers"], {"train": 84, "test": 17})
        chart = eda.chart(self.report)
        self.assertEqual(
            {node.get("id") for node in chart.findall("g")}, {"point-" + k for k in ids}
        )

    def test_sensitivity(self):
        for method, auc, ba, tp, fp, subset in [
            ("original", 0.8604166667, 0.6833333333, 17, 16, 0.8222222222),
            ("clip3", 0.8729166667, 0.7416666667, 22, 20, 0.8305555556),
            ("without_rms_embed", 0.8604166667, 0.725, 21, 20, 0.8138888889),
        ]:
            row = self.report["sensitivity"][method]
            self.assertAlmostEqual(row["overall"]["roc_auc"], auc)
            self.assertAlmostEqual(row["overall"]["balanced_accuracy"], ba)
            self.assertAlmostEqual(row["projections"]["roc_auc"], subset)
            for values in row.values():
                self.assertEqual((values["tp"], values["fp"]), (tp, fp))

    def test_section_against_slide(self):
        rows, _ = eda.delta_eval.prepare(
            eda.fig.load_rows(), eda.ev.read(eda.delta_eval.INPUT)
        )
        _, train, test = next(eda.ev.folds(list(rows.values())))
        _, xy, ratio, w, bias, scores = eda.fig.section(train, test)
        fold = self.report["families"]["llama"]
        np.testing.assert_allclose(ratio, fold["pc_variance"][:2])
        np.testing.assert_allclose(
            xy @ w + bias, [p["section"] for p in fold["points"]]
        )
        np.testing.assert_allclose(scores, [p["full"] for p in fold["points"]])
