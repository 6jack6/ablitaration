import json
import unittest
from xml.etree import ElementTree as ET

import numpy as np
from sklearn.metrics import roc_auc_score

from detector import delta_eval, depth
from detector import det_eval as ev
from documents import legendre


class DepthTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.saved = json.loads(depth.OUT.read_text())

    def test_layer_features(self):
        rows = delta_eval.n.dataset()
        records = ev.read(delta_eval.INPUT)
        prepared, _ = delta_eval.prepare(rows, records)
        for record in records:
            reference = prepared[record["sha256"]]["delta"]
            blocks = depth.blocks(record, reference)
            self.assertEqual(blocks["k3"], blocks["k3_e1_only"])
            layers = record["layers"]
            size = len(layers)
            values = np.array([[layer[k] for k in ("o", "down")] for layer in layers])
            e = values[:, :, 0].mean(axis=1)
            energy = (values[:, :, 2] ** 2).sum(axis=1)
            if energy.sum():
                energy /= energy.sum()
            lo, hi = 33 * size // 100, 67 * size // 100 + 1
            for key, part in zip(
                ("e1_first", "e1", "e1_last"), (e[:lo], e[lo:hi], e[hi:]), strict=True
            ):
                self.assertAlmostEqual(blocks["edges"][key], part.mean())
            for k in depth.KS:
                for j in range(k):
                    mask = k * np.arange(size) // size == j
                    self.assertAlmostEqual(blocks[f"k{k}"][f"e1_{j}"], e[mask].mean())
                    self.assertAlmostEqual(
                        blocks[f"k{k}"][f"energy_{j}"], energy[mask].sum()
                    )
            u = (2 * np.arange(size) + 1) / size - 1
            for j, weight in enumerate([np.ones(size), u, (3 * u * u - 1) / 2]):
                for key in ("leg2", "leg4"):
                    self.assertAlmostEqual(blocks[key][f"energy_P{j}"], energy @ weight)
                    self.assertAlmostEqual(blocks[key][f"e1_P{j}"], (e * weight).mean())

    def test_nested_replay(self):
        result = depth.evaluate()
        names = result["names"]
        self.assertEqual(len(set(names)), 24)
        self.assertTrue(set(names).isdisjoint(result["aliases"]))
        for mode in depth.MODES:
            run = result[mode]
            self.assertEqual(run["selected"], self.saved[mode]["selected"])
            ids = [h for group in run["test_sha256"].values() for h in group]
            self.assertEqual(len(ids), 110)
            self.assertEqual(set(ids), set(result["samples"]))
            for family, inner in run["inner"].items():
                self.assertEqual(set(inner), set(names))
                for candidate in inner.values():
                    self.assertEqual(
                        set(candidate["by_family"]), set(ev.FAMILIES) - {family}
                    )
                    self.assertAlmostEqual(
                        candidate["mean"],
                        np.mean(list(candidate["by_family"].values())),
                    )
                winner = max(names, key=lambda n: round(inner[n]["mean"], 12))
                self.assertEqual(run["selected"][family], winner)
                variants = run["variants"]
                self.assertEqual(
                    variants["nested"]["scores"][family],
                    variants[winner]["scores"][family],
                )
            for key, variant in run["variants"].items():
                for group, stats in variant["macro"].items():
                    for metric, value in stats.items():
                        self.assertAlmostEqual(
                            value,
                            self.saved[mode]["variants"][key]["macro"][group][metric],
                        )
                for family, ids in run["test_sha256"].items():
                    labels = np.array([result["samples"][h][1] for h in ids])
                    mask = ~np.isin(labels, ["O", "P"])
                    self.assertEqual(mask.sum(), 18)
                    y = np.isin(labels[mask], ["A", "S"])
                    s = np.array(variant["scores"][family])[mask]
                    self.assertAlmostEqual(
                        roc_auc_score(y, s),
                        variant["by_family"][family]["projections"]["roc_auc"],
                    )

    def test_weight_plot(self):
        root = legendre.chart()
        self.assertEqual(root.get("viewBox"), "0 0 1200 420")
        for i, expected in enumerate(([1, 1, 1], [-1, 0, 1], [1, -0.5, 1])):
            points = root.find(f"polyline[@id='P{i}']").get("points").split()
            y = [float(points[j].split(",")[1]) for j in (0, len(points) // 2, -1)]
            np.testing.assert_allclose((197 - np.array(y)) / 152, expected)
        ET.indent(root)
        self.assertEqual(
            ET.tostring(root, encoding="utf-8", xml_declaration=True),
            legendre.SVG.read_bytes(),
        )
