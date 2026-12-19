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
        cls.report = json.loads(ei.depth.OUT.read_text())["D1+D2"]
        cls.rows = ei.load_rows()

    def test_permutation_replay(self):
        baseline, drops = ei.importance(self.report, self.rows)
        self.assertAlmostEqual(baseline, 0.8979166666666666)
        self.assertEqual(len(drops), 19)
        # Independent implementation: permute unscaled values, compute AUC by ranks.
        rng = np.random.default_rng(42)
        keys = sorted(self.rows[0][ei.BLOCK])
        for i, family in enumerate(ei.ev.FAMILIES):
            tr = [r for r in self.rows if r["family"] != family]
            te = [r for r in self.rows if r["family"] == family]

            def matrix(rows):
                return np.array([[r[ei.BLOCK][k] for k in keys] for r in rows])

            model = make_pipeline(
                StandardScaler(),
                LogisticRegression(
                    alpha=1.0, class_weight="balanced", max_iter=2000, random_state=0
                ),
            )
            model.fit(matrix(tr), [r["variant"] in ("A", "S") for r in tr])
            z = matrix(te)
            y = np.array([r["variant"] in ("A", "S") for r in te])
            scores = model.decision_function(z)
            np.testing.assert_allclose(
                scores,
                self.report["variants"]["k3"]["scores"][family],
                atol=1e-9,
                rtol=1e-10,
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
        name, tr, te = next(ei.ev.folds(self.rows))
        with self.assertRaises(ValueError):
            ei.fold_drops(
                tr,
                te[::-1],
                self.report,
                name.split(":")[1],
                np.random.default_rng(42),
                2,
            )

    def test_shared_thirds(self):
        records = {r["sha256"]: r for r in ei.ev.read(ei.delta_eval.INPUT)}
        for row in self.rows:
            layers = records[row["sha256"]]["layers"]
            x = row[ei.BLOCK]
            self.assertEqual(len(row["signed_d2"]), 10)
            self.assertEqual(len(x), 19)
            for key, value in row["signed_d2"].items():
                self.assertEqual(x[key], value)
            total = sum(layer[k][2] ** 2 for layer in layers for k in ("o", "down"))
            for j in range(3):
                values = [
                    layer[k]
                    for i, layer in enumerate(layers)
                    if 3 * i // len(layers) == j
                    for k in ("o", "down")
                ]
                self.assertAlmostEqual(x[f"e1_{j}"], np.mean([v[0] for v in values]))
                self.assertAlmostEqual(
                    x[f"energy_{j}"],
                    sum(v[2] ** 2 for v in values) / total if total else 0,
                )

    def test_svg(self):
        svg = ei.build()
        self.assertEqual(svg, ei.OUTPUT.read_bytes())
        root = ET.fromstring(svg)
        ns = "{http://www.w3.org/2000/svg}"
        self.assertEqual(len(root.findall(ns + "circle")), 8)
        labels = [elem.text for elem in root.findall(ns + "text")]
        self.assertTrue(any("8 из 19" in s for s in labels))
        self.assertTrue(any("0,89792" in s for s in labels))
        self.assertIn("0,2092", labels)
        for item in root.findall(ns + "text"):
            self.assertTrue(0 < float(item.get("x")) < 1120)
            self.assertTrue(0 < float(item.get("y")) < 600)
