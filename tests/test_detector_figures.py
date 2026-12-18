import re
import unittest
from collections import Counter
from itertools import combinations
from math import dist
from unittest.mock import patch

import numpy as np
from sklearn.decomposition import PCA
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler

from detector import det_eval as ev
from documents import detector_figures as fig


class DetectorFiguresTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.rows = fig.load_rows()

    def test_bracket(self):
        self.assertEqual(len(ev.check_hashes(self.rows)), 110)
        for family in ev.FAMILIES:
            rows = [r for r in self.rows if r["family"] == family]
            self.assertEqual(len(rows), 22)
            self.assertEqual(
                Counter(map(fig.display_group, rows)),
                {"O": 1, "P": 3, "A": 3, "S": 3, "R": 12},
            )
            self.assertFalse(any(r["series"] == 3 for r in rows))

    def test_families(self):
        xy, ratio = fig.projection(self.rows)
        self.assertEqual(xy.shape, (110, 2))
        np.testing.assert_allclose(ratio, [0.69888418, 0.15793550], atol=1e-8)
        np.testing.assert_allclose(np.cov(xy.T, ddof=0), np.diag(8 * ratio), atol=1e-12)

        chart = fig.families_chart(self.rows)
        self.assertTrue(
            set(fig.FAMILIES) <= {node.text for node in chart.findall("text")}
        )

    def test_section(self):
        prepared, _ = fig.delta_eval.prepare(self.rows, ev.read(fig.delta_eval.INPUT))
        train = [r for r in prepared.values() if r["family"] != "llama"]
        test = [r for r in prepared.values() if r["family"] == "llama"]
        a, b, ratio, w, bias, scores = fig.section(train, test)
        self.assertEqual(a.shape, (88, 2))
        self.assertEqual(b.shape, (22, 2))
        np.testing.assert_allclose(ratio, [0.37535851, 0.23883953], atol=1e-8)
        np.testing.assert_allclose(scores, ev.lr(train, test, fig.BLOCK))
        self.assertEqual(np.count_nonzero((b @ w + bias >= 0) != (scores >= 0)), 12)
        # Independently evaluate the full pipeline at the reconstructed 17D points.
        x, keys = ev.feature_matrix(train, fig.BLOCK)
        scaler = StandardScaler().fit(x)
        pca = PCA(2, svd_solver="full").fit(scaler.transform(x))
        restored = scaler.inverse_transform(pca.inverse_transform(b))
        projected = [
            r | {fig.BLOCK: dict(zip(keys, values))}
            for r, values in zip(test, restored)
        ]
        np.testing.assert_allclose(
            b @ w + bias, ev.lr(train, projected, fig.BLOCK), atol=1e-10
        )
        altered = fig.section(train, projected)
        for i in (0, 2, 3, 4):
            np.testing.assert_array_equal(altered[i], (a, b, ratio, w, bias)[i])
        root = fig.pca_chart(self.rows)
        self.assertEqual(
            Counter(p.get("fill") for p in root.findall("polygon")),
            {fig.POSITIVE: 2, fig.NEGATIVE: 2},
        )

    def test_markers(self):
        expected = {f"point-{r['sha256'][:16]}" for r in self.rows}
        for chart in (fig.pca_chart, fig.families_chart):
            root = chart(self.rows)
            points = root.findall("g[@id]")
            legend = [node for node in root.findall("g") if "id" not in node.attrib]
            self.assertEqual(len(legend), 5)
            random_points = [p for p in points if p.get("data-group") == "R"]
            self.assertEqual(len(random_points), 60)
            for point in random_points:
                self.assertEqual(point.get("stroke"), fig.TEAL)
                self.assertEqual(point.get("fill"), "white")
                self.assertIsNotNone(point.find("circle"))
            self.assertEqual(
                [node.text for node in root.findall("text")][:5],
                [
                    "Full abliteration",
                    "Selective abliteration",
                    "Случайная ортогонализация",
                    "Pruning",
                    "Original",
                ],
            )
            self.assertEqual({p.get("id") for p in points}, expected)
            self.assertEqual(len(points), 110)
            positions = [
                tuple(map(float, re.findall(r"[\d.]+", p.get("transform"))))
                for p in points
            ]
            self.assertGreater(
                min(dist(a, b) for a, b in combinations(positions, 2)), 17.98
            )

    def test_tied_scores(self):
        y = np.array([1, 0, 1, 0])
        scores = np.array([[3, 1, 1, 2], [0, 0, 0, 0]])
        np.testing.assert_allclose(
            fig.auc(y, scores), [roc_auc_score(y, s) for s in scores]
        )

    def test_lofo_permutation(self):
        block = fig.BLOCK
        expected = 0.8604166666666667
        with patch.object(ev, "lr", wraps=ev.lr) as model:
            baseline, drops = fig.importance(self.rows, repeats=2)
        self.assertAlmostEqual(baseline.mean(), expected)
        self.assertEqual(set(drops), set(fig.FEATURES))
        self.assertEqual(
            Counter(v[0] for v in fig.FEATURES.values()), {"D1": 10, "D2": 7}
        )
        example = model.call_args_list[0].args[0][0]
        for group, block_key in (("D1", "signed_d2"), ("D2", "delta")):
            displayed = {
                key for key, (prefix, _) in fig.FEATURES.items() if prefix == group
            }
            self.assertEqual(displayed, set(example[block_key]))
        self.assertEqual(model.call_count, 5)
        for i, call in enumerate(model.call_args_list):
            train, batch, _ = call.args
            test = batch[:22]
            ev.assert_disjoint(f"lofo:{ev.FAMILIES[i]}", train, batch)
            self.assertEqual(len(train), 88)
            y = [ev.LABEL[r["variant"]] for r in test]
            self.assertAlmostEqual(
                baseline[i], roc_auc_score(y, ev.lr(train, test, block))
            )
            for j, key in enumerate(drops):
                for start in (22 + 44 * j, 44 + 44 * j):
                    perm = batch[start : start + 22]
                    self.assertEqual(
                        sorted(r[block][key] for r in perm),
                        sorted(r[block][key] for r in test),
                    )
                    for a, b in zip(test, perm):
                        self.assertEqual(
                            b, {**a, block: {**a[block], key: b[block][key]}}
                        )
                if i == 0:
                    scores = [
                        ev.lr(train, batch[start : start + 22], block)
                        for start in (22 + 44 * j, 44 + 44 * j)
                    ]
                    self.assertAlmostEqual(
                        drops[key][i],
                        baseline[i] - np.mean([roc_auc_score(y, s) for s in scores]),
                    )
