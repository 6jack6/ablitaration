import json
import unittest
from unittest.mock import patch

import numpy as np
from sklearn.metrics import balanced_accuracy_score, roc_auc_score

from detector import nonlinear as nl


class NonlinearTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.rows = nl.dataset()
        cls.folds = [f for f in nl.base.folds(cls.rows) if f[0].startswith("lofo:")]

    def test_expansions_and_auc_ties(self):
        x = np.array([[1., 2., 3.], [4., 5., 6.]])
        for method, expected in (
            ("linear", [1, 2, 3]),
            ("squares", [1, 2, 3, 1, 4, 9]),
            ("interactions", [1, 2, 3, 2, 3, 6]),
            ("poly2", [1, 2, 3, 1, 2, 3, 4, 6, 9]),
        ):
            a, z = nl.expand(method, x, x[:1])
            np.testing.assert_array_equal(a[0], expected)
            np.testing.assert_array_equal(z, a[:1])
        y = np.array([0, 1, 1, 0])
        score = np.array([1., 2., 1., 0.])
        self.assertEqual(nl.auc(y, score), roc_auc_score(y, score))

    def test_isolation(self):
        name, train, test = self.folds[0]
        with self.assertRaises(ValueError):
            nl.fold(name, train + test[:1], test)
        with self.assertRaises(ValueError):
            nl.fold(name, train, [dict(test[0], sha256=train[0]["sha256"])] + test[1:])
        with patch.object(nl, "scaled", wraps=nl.scaled) as scaled:
            original = nl.fold(name, train, test)
        self.assertEqual(scaled.call_count, 15)
        allowed = {r["sha256"] for r in train}
        for call in scaled.call_args_list[:12]:
            tr, val, _ = call.args
            self.assertEqual((len(tr), len(val)), (66, 22))
            self.assertEqual({r["sha256"] for r in tr + val}, allowed)
            self.assertFalse({r["family"] for r in tr} & {r["family"] for r in val})
        changed = dict(test[0], variant="A" if test[0]["variant"] != "A" else "P")
        for block in nl.BLOCKS.values():
            changed[block] = {k: v + 1 for k, v in changed[block].items()}
        other = nl.fold(name, train, [changed] + test[1:])
        self.assertEqual(original["inner_roc_auc"], other["inner_roc_auc"])
        self.assertEqual(original["selected"], other["selected"])
        for block, methods in original["scores"].items():
            for key, scores in methods.items():
                np.testing.assert_allclose(scores[1:], other["scores"][block][key][1:],
                                           rtol=0, atol=1e-12)

    def test_replay(self):
        report = nl.evaluate()
        json.dumps(report, allow_nan=False)
        ref = json.loads(nl.delta.OUTPUT.read_text())["lofo"]
        self.assertEqual(len(report["folds"]), 5)
        self.assertCountEqual([h for f in report["folds"] for h in f["test_sha256s"]],
                              [r["sha256"] for r in self.rows])
        for block, source in nl.BLOCKS.items():
            for group in ("overall", "projections"):
                self.assertEqual(report["macro"][block]["fixed_lr"][group],
                                 ref["macro"][group][source])
        for fold, (name, tr, te) in zip(report["folds"], self.folds, strict=True):
            family = fold["family"]
            self.assertEqual(name, "lofo:" + family)
            self.assertNotIn(family, fold["inner_families"])
            self.assertEqual(len(fold["inner_families"]), 4)
            chosen = fold["selected"]
            for block, source in nl.BLOCKS.items():
                expected = nl.base.lr(nl.n.bracket.canonical(tr), nl.n.bracket.canonical(te), source)
                np.testing.assert_array_equal(fold["scores"][block]["fixed_lr"], expected)
                for method, grid in nl.GRID.items():
                    table = fold["inner_roc_auc"][block][method]
                    means = np.mean(table, axis=1)
                    pick = chosen[block][method]
                    self.assertAlmostEqual(pick["inner_roc_auc"], max(means))
                    self.assertAlmostEqual(means[grid.index(pick["params"])], max(means))
                self.assertEqual(chosen[block]["nested_pick"]["inner_roc_auc"],
                                 max(chosen[block][m]["inner_roc_auc"] for m in nl.GRID))
            self.assertEqual(chosen["global"]["nested_pick"]["inner_roc_auc"],
                             max(chosen[b]["nested_pick"]["inner_roc_auc"] for b in nl.BLOCKS))
            y = nl.labels(te)
            mask = np.array([r["variant"] not in ("O", "P") for r in te])
            self.assertEqual(mask.sum(), 18)
            for block, methods in fold["scores"].items():
                pick = chosen[block]["nested_pick"]
                self.assertEqual(methods["nested_pick"], fold["scores"][pick["block"]][pick["method"]])
                for method, scores in methods.items():
                    score = np.array(scores)[mask]
                    metrics = report["by_family"][family][block][method]
                    self.assertEqual(metrics["overall"]["tp"], metrics["projections"]["tp"])
                    self.assertEqual(metrics["overall"]["fp_R"], metrics["projections"]["fp"])
                    self.assertAlmostEqual(metrics["projections"]["roc_auc"], roc_auc_score(y[mask], score))
                    self.assertAlmostEqual(metrics["projections"]["balanced_accuracy"],
                                           balanced_accuracy_score(y[mask], score >= 0))
