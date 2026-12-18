import unittest
from unittest.mock import patch

import numpy as np
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler

from detector import boosting
from detector import normalization as n


class BoostingTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.rows = boosting.dataset()
        cls.split, cls.train, cls.test = next(n.base.folds(cls.rows))

    def test_splits(self):
        self.assertEqual(len(n.base.check_hashes(self.rows)), 110)
        for protocol, count in (("lofo", 5), ("strict", 15)):
            held = []
            folds = 0
            for name, train, test in n.base.folds(self.rows):
                if not name.startswith(protocol + ":"):
                    continue
                n.base.assert_disjoint(name, train, test)
                self.assertFalse(
                    {r["family"] for r in train} & {r["family"] for r in test}
                )
                held.extend(test)
                folds += 1
            self.assertEqual(folds, count)
            self.assertEqual(len(n.base.check_hashes(held)), 110)
            self.assertEqual(sum(r["variant"] not in ("O", "P") for r in held), 90)
        with self.assertRaises(ValueError):
            boosting.fold(self.split, self.train + self.test[:1], self.test)

    def test_train_only_scaling(self):
        normal = {key: (x, z) for key, x, z in boosting.inputs(self.train, self.test)}
        self.assertEqual(len(normal), 18)
        altered = [self.test[-1]] + self.test[1:]
        for key, x, z in boosting.inputs(self.train, altered):
            np.testing.assert_array_equal(x, normal[key][0])
            np.testing.assert_array_equal(z[1:], normal[key][1][1:])
        for block in boosting.ablation.blocks(self.train[0]):
            x, _ = n.base.feature_matrix(self.train, block)
            z, _ = n.base.feature_matrix(self.test, block)
            scaled = StandardScaler().fit(x).transform(z)
            np.testing.assert_allclose(normal[block][1], scaled)
            if block in ("d1", "d2", "d3"):
                np.testing.assert_allclose(normal[block + "_ln"][1], n.layer_norm(z))
                np.testing.assert_allclose(
                    normal[block + "_standard_ln"][1], n.layer_norm(scaled)
                )

    def test_same_predictions_for_both_subsets(self):
        variants = np.array([r["variant"] for r in self.test])
        y = np.isin(variants, ["A", "S"])
        mask = ~np.isin(variants, ["O", "P"])
        scores = np.arange(len(y)) % 5 - 2
        with patch.object(boosting, "fit_predict", return_value=scores) as predict:
            result = boosting.fold(self.split, self.train, self.test)
        self.assertEqual(predict.call_count, 18)
        actual = result["d1"]
        self.assertAlmostEqual(actual["roc_auc"], roc_auc_score(y, scores))
        self.assertAlmostEqual(actual["projection_roc_auc"], roc_auc_score(y[mask], scores[mask]))
        self.assertEqual(actual["tp"], sum(scores[y] >= 0))
        self.assertEqual(actual["fp"], sum(scores[~y] >= 0))
        macro = boosting.summarize([result, result])["d1"]
        self.assertEqual(macro["fp"]["values"], [2 * actual["fp"]])
        self.assertEqual(macro["roc_auc"]["mean"], actual["roc_auc"])

    def test_fixed_configuration_and_weights(self):
        from sklearn.ensemble import GradientBoostingClassifier

        _, x, z = next(boosting.inputs(self.train, self.test))
        y = np.array([int(r["variant"] in ("A", "S")) for r in self.train])
        model = GradientBoostingClassifier(n_estimators=40, learning_rate=0.05,
                                           max_depth=2, min_samples_leaf=5,
                                           subsample=1.0, random_state=42)
        model.fit(x, y, sample_weight=np.where(y, 88 / 48, 88 / 128))
        actual = boosting.fit_predict(x, y, z)
        np.testing.assert_array_equal(actual, model.decision_function(z))
        np.testing.assert_array_equal(actual, boosting.fit_predict(x, y, z))
        changed = z.copy()
        changed[0] = 100
        np.testing.assert_array_equal(actual[1:], boosting.fit_predict(x, y, changed)[1:])
