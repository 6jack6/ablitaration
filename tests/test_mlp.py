import unittest
from importlib.util import find_spec
from unittest.mock import patch

import numpy as np
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler

from detector import mlp
from detector import normalization as n


class MLPTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.rows = mlp.dataset()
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
            mlp.fold(self.split, self.train + self.test[:1], self.test)

    def test_train_only_scaling(self):
        normal = {key: (x, z) for key, x, z in mlp.inputs(self.train, self.test)}
        self.assertEqual(len(normal), 18)
        altered = [self.test[-1]] + self.test[1:]
        for key, x, z in mlp.inputs(self.train, altered):
            np.testing.assert_array_equal(x, normal[key][0])
            np.testing.assert_array_equal(z[1:], normal[key][1][1:])
        for block in mlp.ablation.blocks(self.train[0]):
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
        with patch.object(
            mlp, "fit_predict", return_value=[scores, -scores]
        ) as predict:
            result = mlp.fold(self.split, self.train, self.test, seeds=(0, 1))
        self.assertEqual(predict.call_count, 18)
        for expected, actual in zip((scores, -scores), result["d1"]):
            self.assertAlmostEqual(actual["roc_auc"], roc_auc_score(y, expected))
            self.assertAlmostEqual(
                actual["projection_roc_auc"], roc_auc_score(y[mask], expected[mask])
            )
            self.assertEqual(actual["tp"], sum(expected[y] >= 0))
            self.assertEqual(actual["fp"], sum(expected[~y] >= 0))
        macro = mlp.summarize([result, result])["macro"]["d1"]
        self.assertEqual(macro["fp"]["values"], [2 * r["fp"] for r in result["d1"]])
        self.assertAlmostEqual(macro["roc_auc"]["mean"], 0.5)
        self.assertAlmostEqual(
            macro["roc_auc"]["std"], abs(roc_auc_score(y, scores) - 0.5)
        )

    @unittest.skipUnless(find_spec("torch"), "optional PyTorch")
    def test_independent_seeds_match_single_network(self):
        import torch
        from torch import nn

        threads = torch.get_num_threads()
        self.addCleanup(torch.set_num_threads, threads)
        torch.set_num_threads(1)
        _, x, z = next(mlp.inputs(self.train, self.test))
        y = np.array([int(r["variant"] in ("A", "S")) for r in self.train])
        batch = mlp.fit_predict(x, y, z, (0, 1))
        self.assertFalse(np.allclose(batch[0], batch[1]))
        np.testing.assert_array_equal(batch, mlp.fit_predict(x, y, z, (1, 0))[::-1])
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(1)
            model = nn.Sequential(
                nn.Linear(8, 16),
                nn.GELU(),
                nn.Linear(16, 8),
                nn.GELU(),
                nn.Linear(8, 1),
            )
        optimizer = torch.optim.AdamW(model.parameters(), lr=0.003, weight_decay=0.01)
        weights = torch.Tensor(np.where(y, 88 / 48, 88 / 128))
        loss = nn.BCEWithLogitsLoss(weight=weights)
        for _ in range(100):
            optimizer.zero_grad()
            loss(model(torch.Tensor(x)).flatten(), torch.Tensor(y)).backward()
            optimizer.step()
        single = model(torch.Tensor(z)).detach().numpy().ravel()
        # Float32 matrix products can round differently in batched kernels.
        np.testing.assert_allclose(batch[1], single, rtol=1e-5, atol=1e-5)
        np.testing.assert_array_equal(batch[1] >= 0, single >= 0)
        truth = [r["variant"] in ("A", "S") for r in self.test]
        self.assertEqual(roc_auc_score(truth, batch[1]), roc_auc_score(truth, single))
        changed = z.copy()
        changed[0] = 100
        np.testing.assert_array_equal(
            batch[:, 1:], mlp.fit_predict(x, y, changed, (0, 1))[:, 1:]
        )
