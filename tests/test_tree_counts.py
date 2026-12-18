import unittest
from unittest.mock import patch

import numpy as np
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.metrics import average_precision_score
from sklearn.utils.class_weight import compute_sample_weight

from detector import tree_counts as t


class TreeCountsTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.rows = t.boosting.dataset()
        cls.prepared, cls.columns = t.paired.prepare(cls.rows)

    def test_stages_match_individual_fits(self):
        self.assertEqual(t.COUNTS, (5, 10, 20, 30, 40))
        for name, train, test in t.n.base.folds(self.rows):
            if name not in ("lofo:llama", "strict:granite:1"):
                continue
            y = np.array([int(r["variant"] in ("A", "S")) for r in train])
            inputs = list(t.boosting.inputs(train, test))
            inputs += list(t.paired_inputs(train, test, self.prepared, self.columns))
            for key, x, z in inputs:
                if key not in ("d2_proxies", "signed_only", "symmetric_d2", "d1_ln"):
                    continue
                with patch.object(GradientBoostingClassifier, "fit", autospec=True,
                                  side_effect=GradientBoostingClassifier.fit) as fit:
                    staged = t.stages(x, y, z)
                    self.assertEqual(fit.call_count, 1)
                self.assertEqual(tuple(staged), t.COUNTS)
                for count, scores in staged.items():
                    model = GradientBoostingClassifier(**(t.boosting.PARAMS | {"n_estimators": count}))
                    model.fit(x, y, sample_weight=compute_sample_weight("balanced", y))
                    np.testing.assert_array_equal(scores, model.decision_function(z))

    def test_splits_metrics_and_overlap(self):
        seen = {"lofo": [], "strict": []}
        for name, train, test in t.n.base.folds(self.rows):
            split = name.split(":")[0]
            if split not in seen:
                continue
            t.n.base.assert_disjoint(name, train, test)
            seen[split].extend(r["sha256"] for r in test)
            if name != "strict:llama:0":
                continue
            with self.assertRaises(ValueError):
                t.fold(name, train + test[:1], test, self.prepared, self.columns)
            scores = np.arange(len(test)) - 3
            with patch.object(t, "stages", return_value=dict.fromkeys(t.COUNTS, scores)) as predict:
                fold = t.fold(name, train, test, self.prepared, self.columns)
            self.assertEqual(predict.call_count, 31)
            variants = np.array([r["variant"] for r in test])
            mask = ~np.isin(variants, ["O", "P"])
            ap = average_precision_score(np.isin(variants[mask], ["A", "S"]), scores[mask])
            report = t.summarize([fold, fold])
            for group, size in (("base", 18), ("paired", 13)):
                for count in t.COUNTS:
                    results = report[group][str(count)]
                    self.assertEqual(len(results), size)
                    for row in results.values():
                        self.assertEqual(row["projection_ap"], ap)
                        self.assertEqual(row["fp_R"] + row["fp_O"] + row["fp_P"], row["fp"])
                        self.assertEqual(row["tp"] + row["fp"], 2 * sum(scores >= 0))
        for hashes in seen.values():
            self.assertCountEqual(hashes, [r["sha256"] for r in self.rows])
