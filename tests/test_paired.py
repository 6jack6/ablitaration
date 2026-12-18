import unittest

from documents.paired import calculate
from study.analysis import paired, read


class AppendixTests(unittest.TestCase):
    def test_pilot(self):
        # Both remaining misses are among the seven regex misses on Qwen.
        self.assertEqual(paired(15, 0, 5)[-1], 0.0625)
        self.assertEqual(paired(30, 0, 5)[-1], 0.0625)
        for tp, recall, f1 in ((14, 66.7, 80.0), (19, 90.5, 95.0)):
            self.assertEqual(round(100 * tp / 21, 1), recall)
            self.assertEqual(round(200 * tp / (21 + tp), 1), f1)

    def test_published_aggregates(self):
        rows = read("paired.csv")
        self.assertEqual(calculate(rows), rows)
        family = [r for r in rows if r["holm"]]
        self.assertEqual(len(family), 40)
        significant = [r for r in family if float(r["holm"]) < 0.05]
        self.assertEqual(sum(r["metric"] == "RR" for r in significant), 8)
        self.assertEqual(len(significant), 14)
        for r in family:
            if r["baseline"] == "Full V2" and r["metric"] != "RR":
                self.assertGreater(float(r["holm"]), 0.05)
        gap = next(r for r in rows if r["baseline"] == "Full V2"
                   and r["model"] == "qwen" and r["metric"] == "RR")
        self.assertAlmostEqual(float(gap["delta"]), 9.8)
        self.assertAlmostEqual(float(gap["low"]), 6.86, places=2)
        self.assertAlmostEqual(float(gap["high"]), 12.74, places=2)

    def test_invalid_transitions(self):
        rows = read("paired.csv")
        with self.assertRaises(ValueError):
            calculate(rows[:-1])
        with self.assertRaises(ValueError):
            calculate(rows + rows[:1])
        rows[0]["lost"] = str(int(rows[0]["lost"]) + 1)
        with self.assertRaises(ValueError):
            calculate(rows)
