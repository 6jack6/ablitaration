import json
import unittest
from unittest.mock import patch

import numpy as np
from sklearn.metrics import balanced_accuracy_score

from detector import delta_eval as d


def layer(o=0., down=0., pair=0., prev_o=0., prev_down=0.):
    def triple(norm):
        return [0.8, 0.2, norm] if norm else [0., 0., 0.]
    return {"o": triple(o), "down": triple(down), "pair": pair,
            "prev_o": prev_o, "prev_down": prev_down}


def synthetic(rows):
    records = []
    for r in rows:
        norm = r["d2"]["norm"]
        layers = [layer(norm, norm) for _ in range(6)]
        if norm:
            for i, item in enumerate(layers):
                for kind in ("o", "down"):
                    item[kind][0] = (0.7 if r["variant"] in d.bracket.TARGETS else 0.3) + i / 100
        records.append({k: r[k] for k in ("family", "variant", "series", "sha256")} | {"layers": layers})
    return records


class DeltaTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.rows = d.n.dataset()
        cls.records = synthetic(cls.rows)

    def test_inclusive_band_zero_fill_and_applicability(self):
        # Six layers, band is 1..4 inclusive. A valid zero cosine contributes to the mean.
        layers = [layer(1), layer(2, 3, 0.6, 0.4), layer(), layer(),
                  layer(4, 5), layer(6, prev_o=0.8)]
        layers[0]["o"][0] = 0.2
        layers[5]["o"][0] = 0.4
        raw, delta = d.features(layers, 3.5)
        self.assertAlmostEqual(raw["e1"], 0.4)
        self.assertAlmostEqual(raw["e1_band_changed"], 0.8)
        self.assertAlmostEqual(raw["e1_all_changed"], 3.8 / 6)
        self.assertAlmostEqual(raw["e1_all_zero"], 3.8 / 12)
        self.assertAlmostEqual(delta["h"], 0.2)
        self.assertAlmostEqual(delta["pair"], 0.3)
        self.assertAlmostEqual(delta["prev"], 0.6)
        self.assertAlmostEqual(delta["energy_0"], 14 / 91)
        self.assertEqual(delta["energy_1"], 0)
        self.assertAlmostEqual(delta["energy_2"], 77 / 91)
        raw, delta = d.features([layer() for _ in range(6)], 0.)
        self.assertFalse(any(raw.values()) or any(delta.values()))
        raw, _ = d.features([layer(1)] + [layer() for _ in range(5)], 1.)
        self.assertEqual(raw["e1_band_changed"], 0.)

    def test_malformed_layers_and_norm(self):
        for bad in ([], [layer(prev_o=0.1)], [layer(1, pair=0.1)],
                    [dict(layer(), o=[0.1, 0.1, 0])], [dict(layer(), o=[1.5, 0., 1.])],
                    [dict(layer(), down=[0., float("nan"), 0.])],
                    [dict(layer(), pair=False)], [dict(layer(), o=[1, 2])]):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                d.features(bad, 0.)
        with self.assertRaisesRegex(ValueError, "norm mismatch"):
            d.features([layer(0.1, 0.5)], 0.1)

    def test_strict_sha_join(self):
        first = self.records[0]
        for edit in ({"sha256": "a" * 64}, {"sha256": self.records[-1]["sha256"]},
                     {"series": True}, {"variant": "bad"}, {"family": "bad"},
                     {"layers": first["layers"][:-1]}, {"extra": 1}):
            with self.subTest(edit=edit), self.assertRaises(ValueError):
                d.prepare(self.rows, [dict(first, **edit)] + self.records[1:])
        with self.assertRaises(ValueError):
            d.prepare(self.rows, self.records[:-1])

    def test_youden_and_raw_direction(self):
        y = np.array([False, True, False, False, True])
        score = np.array([0.3, 0.2, 0.1, 0.1, 0.8])
        cut = d.youden(y, score)
        self.assertEqual(balanced_accuracy_score(y, score >= cut),
                         max(balanced_accuracy_score(y, score >= t) for t in [*score, np.inf]))
        self.assertGreater(d.youden(y, np.ones(5)), 1.)
        self.assertEqual(d.metrics(np.array(["A", "RA_low"]), np.array([0., 1.]), 0.5)["roc_auc"], 0.)

    def test_train_only(self):
        prepared, _ = d.prepare(self.rows, self.records)
        name, tr, te = next(d.base.folds(self.rows))
        with patch.object(d.base, "lr", wraps=d.base.lr) as lr:
            _, cuts = d.fold(name, tr, te, prepared)
            self.assertEqual(lr.call_count, 4)
        for r in te:
            prepared[r["sha256"]]["raw"] = dict.fromkeys(d.E1, 1.)
        _, altered = d.fold(name, tr, te, prepared)
        self.assertEqual(cuts, altered)
        with self.assertRaises(ValueError):
            d.fold(name, tr + te[:1], te, prepared)

    def test_replay(self):
        report = d.evaluate(self.records[::-1])
        json.dumps(report, allow_nan=False)
        ref = json.loads(d.paired.OUTPUT.read_text())
        self.assertEqual(len(report["columns"]["delta"]), 7)
        self.assertEqual(report["e1_groups"]["R"]["n"], 60)
        self.assertEqual(report["e1_groups"]["O"]["max"], 0.)
        for split, count in (("lofo", 5), ("strict", 15)):
            result = report[split]
            self.assertEqual(result["n_folds"], count)
            self.assertEqual(set(result["by_family"]), set(d.FAMILIES))
            macro = result["macro"]
            for group, pos, neg in (("overall", 30, 80), ("projections", 30, 60),
                                    ("A_vs_RA", 15, 30), ("S_vs_RS", 15, 30), ("A_S_vs_OP", 30, 20)):
                self.assertEqual(macro[group]["e1"]["roc_auc"], 1.)
                self.assertEqual(macro[group]["e1"]["balanced_accuracy"], 1.)
                for key, m in macro[group].items():
                    self.assertEqual(m["tp"] + m["fn"], pos)
                    self.assertEqual(m["tn"] + m["fp"], neg)
                    self.assertEqual(m["fp_O"] + m["fp_P"] + m["fp_R"], m["fp"])
                    if group == "projections":
                        self.assertEqual(m["tp"], macro["overall"][key]["tp"])
                        self.assertEqual(m["fp"], macro["overall"][key]["fp_R"])
            for k, v in ref[split]["lr"]["signed_d2"].items():
                group = "projections" if k.startswith("projection_") else "overall"
                self.assertAlmostEqual(macro[group]["signed_d2"][k.removeprefix("projection_")], v["mean"])
