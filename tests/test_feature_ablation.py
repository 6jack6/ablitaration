import json
import math
import unittest
from unittest.mock import patch

from detector import feature_ablation as a
from detector import normalization as n


class FeatureAblationTests(unittest.TestCase):
    def test_transforms(self):
        d1 = dict(rms_o=8, rms_down=2, rms_embed=4, zero_frac=0.04)
        d2 = dict(norm=5, zhao=0.6)
        rel, proxy = a.derived(d1, d2)
        self.assertAlmostEqual(rel["log_o_down"], math.log(4))
        self.assertAlmostEqual(rel["log_embed_relative"], 0)
        self.assertAlmostEqual(rel["sqrt_zero_frac"], 0.2)
        self.assertEqual(proxy, {"explained_proxy": 4., "residual_proxy": 3.})
        zero, original = a.derived(dict(d1, zero_frac=0), dict(norm=0, zhao=1))
        self.assertEqual(zero["sqrt_zero_frac"], 0)
        self.assertEqual(sum(original.values()), 0)
        for invalid in (dict(d1, rms_o=0), dict(d1, zero_frac=-1), dict(d1, rms_down=math.nan)):
            with self.assertRaises(ValueError):
                a.derived(invalid, d2)
        with self.assertRaises(ValueError):
            a.derived(d1, dict(d2, zhao=1.1))

    def test_columns(self):
        row = n.with_d3(n.dataset())[0]
        blocks = a.blocks(row)
        self.assertEqual(set(blocks["d3_without_zhao"]), set(row["d3"]) - {"d2_zhao"})
        self.assertEqual(set(blocks["d3_without_norm"]), set(row["d3"]) - {"d2_norm"})
        self.assertEqual(set(blocks["d2_norm_only"]), {"norm"})
        self.assertEqual(set(blocks["d2_zhao_only"]), {"zhao"})
        self.assertEqual(len(blocks["d1_relative"]), 11)
        self.assertEqual(len(blocks["d2_proxies"]), 4)
        self.assertEqual(len(blocks["d3_both"]), 15)
        self.assertEqual(blocks["d3_both"], blocks["d3_relative"] | blocks["d3_proxies"])
        self.assertEqual(a.blocks(dict(row, variant="P", family="other", series=1)), blocks)

    def test_replay_and_slices(self):
        baseline = n.evaluate()
        with patch.object(n.base, "lr", wraps=n.base.lr) as lr:
            report = a.evaluate()
            self.assertEqual(lr.call_count, 20 * 12)
        json.dumps(report, allow_nan=False)
        self.assertEqual(report["n"], 110)
        for split, count in (("lofo", 5), ("strict", 15)):
            result = report[split]
            self.assertEqual(result["n_folds"], count)
            for key in ("d1", "d2", "d3"):
                self.assertEqual(result["macro"][key], baseline[split]["macro"][key + "_standard"])
            for key, row in result["macro"].items():
                sub = result["projections"][key]
                self.assertEqual(row["tp"] + row["fn"], 30)
                self.assertEqual(row["fp"] + row["tn"], 80)
                self.assertEqual(sub["fp"] + sub["tn"], 60)
                self.assertEqual(sub["tp"], row["tp"])
                self.assertEqual(sub["fp"], row["fp_R"])
                self.assertEqual(sub["roc_auc"], row["projection_roc_auc"])
