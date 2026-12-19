import json
import unittest
from xml.etree import ElementTree as ET

import numpy as np
from scipy.stats import rankdata
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from documents import extended_importance as ei


class ExtendedImportanceTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.report = json.loads(ei.w.OUTPUT.read_text())
        cls.rows, _ = ei.w.prepare(ei.w.nl.dataset(), ei.w.base.read(ei.w.INPUT))

    def test_permutation_replay(self):
        baseline, drops = ei.importance(self.report, self.rows)
        self.assertAlmostEqual(baseline, 0.9145833333333334)
        self.assertEqual(len(drops), 25)
        # Independent implementation: permute unscaled values, compute AUC by ranks.
        rng = np.random.default_rng(42)
        keys = sorted(self.rows[0][ei.BLOCK])
        for i, fold in enumerate(self.report["folds"]):
            family = fold["family"]
            tr = [r for r in self.rows if r["family"] != family]
            te = [r for r in self.rows if r["family"] == family]

            def matrix(rows):
                return np.array([[r[ei.BLOCK][k] for k in keys] for r in rows])

            alpha = fold["selected"][ei.BLOCK]["linear"]["params"]["alpha"]
            model = make_pipeline(
                StandardScaler(),
                LogisticRegression(
                    alpha=alpha, class_weight="balanced", max_iter=2000, random_state=0
                ),
            )
            model.fit(matrix(tr), [r["variant"] in ("A", "S") for r in tr])
            z = matrix(te)
            y = np.array([r["variant"] in ("A", "S") for r in te])
            scores = model.decision_function(z)
            np.testing.assert_allclose(
                scores, fold["scores"][ei.BLOCK]["linear"], atol=1e-12, rtol=0
            )
            before = roc_auc_score(y, scores)
            indices = np.array([rng.permutation(len(te)) for _ in range(500)])
            for j, key in enumerate(keys):
                batch = np.broadcast_to(z, (500, *z.shape)).copy()
                batch[:, :, j] = z[indices, j]
                pred = model.decision_function(batch.reshape(-1, len(keys))).reshape(
                    500, -1
                )
                ranks = rankdata(pred, axis=1, method="average")
                auc = (ranks[:, y].sum(axis=1) - 21) / 96
                self.assertAlmostEqual(drops[key][i], before - auc.mean(), places=12)

    def test_reject_misaligned_fold(self):
        ref = self.report["folds"][0]
        _, tr, te = next(ei.w.base.folds(self.rows))
        with self.assertRaises(ValueError):
            ei.fold_drops(
                tr,
                te[::-1],
                ref,
                self.report["columns"][ei.BLOCK],
                np.random.default_rng(42),
                2,
            )

    def test_svg(self):
        svg = ei.build()
        self.assertEqual(svg, ei.OUTPUT.read_bytes())
        root = ET.fromstring(svg)
        ns = "{http://www.w3.org/2000/svg}"
        self.assertEqual(len(root.findall(ns + "circle")), 8)
        labels = [elem.text for elem in root.findall(ns + "text")]
        self.assertTrue(any("8 из 25" in s for s in labels))
        self.assertTrue(any("0,91458" in s for s in labels))
        self.assertIn("0,1939", labels)
        for item in root.findall(ns + "text"):
            self.assertTrue(0 < float(item.get("x")) < 1120)
            self.assertTrue(0 < float(item.get("y")) < 600)
