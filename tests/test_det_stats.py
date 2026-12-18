import math
import unittest
from importlib.util import find_spec

if find_spec("torch") is None or find_spec("safetensors") is None:
    raise unittest.SkipTest("optional weight dependencies missing")
import torch

torch.set_num_threads(1)

from detector import det_stats


class StatsTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(4)
        self.original = torch.randn(12, 9).to(torch.bfloat16)
        self.edited = self.original.clone()
        self.edited[:1] = 0

    def test_d1_does_not_depend_on_original_or_delta(self):
        a = det_stats.Stats()
        b = det_stats.Stats()
        a.add("o", 0, self.edited, self.original)
        changed_reference = torch.randn_like(self.original)
        b.add("o", 0, self.edited, changed_reference)
        self.assertEqual(a.finish()[0], b.finish()[0])

    def test_zhao_rank_one_projection_is_small(self):
        torch.manual_seed(8)
        w = torch.randn(16, 11).to(torch.bfloat16)
        direction = torch.nn.functional.normalize(torch.randn(16, 1), dim=0)
        edited = (w.float() - direction @ (direction.T @ w.float())).to(torch.bfloat16)
        stats = det_stats.Stats()
        stats.add("down", 0, edited, w)
        d1, d2 = stats.finish()
        self.assertLess(d2["zhao"], 0.2)
        self.assertGreater(d2["norm"], 0)
        self.assertTrue(all(math.isfinite(x) for x in (*d1.values(), *d2.values())))

    def test_unchanged_and_o_baseline(self):
        stats = det_stats.Stats()
        stats.add("embed", -1, self.original, self.original)
        d1, d2 = stats.finish()
        self.assertEqual(d2, {"zhao": 1.0, "norm": 0.0})
        self.assertEqual(set(d1), set(det_stats.D1_KEYS))

    def test_neighbor_alignment_and_fixed_numeric_schema(self):
        stats = det_stats.Stats()
        stats.add("o", 0, self.original, self.original)
        stats.add("o", 1, self.original.clone(), self.original)
        d1, d2 = stats.finish()
        self.assertAlmostEqual(d1["neighbor_alignment"], 1.0, places=6)
        self.assertEqual(set(d2), set(det_stats.D2_KEYS))

    def test_entropy_matches_known_singular_values(self):
        # A 2x2 diagonal BF16 matrix has exactly known singular values [4, 3].
        w = torch.diag(torch.tensor([3.0, 4.0], dtype=torch.bfloat16))
        stats = det_stats.Stats()
        stats.add("o", 0, w, w)
        d1, _ = stats.finish()
        p = torch.tensor([4 / 7, 3 / 7], dtype=torch.float64)
        expected = float(-(p * p.log()).sum() / math.log(2))
        self.assertAlmostEqual(d1["spectral_entropy_norm"], expected, places=6)

    def test_d2_uses_only_changed_o_down_and_has_no_magnitude_cutoff(self):
        # An edited embedding must not affect D2, while a sub-1e-8 residual-writing
        # change must still be included (in BF16 this is representable near zero).
        base = torch.zeros((4, 4), dtype=torch.bfloat16)
        tiny = base.clone()
        tiny[0, 0] = 1e-9
        embedding = torch.ones((4, 4), dtype=torch.bfloat16)
        changed_o = self.original.clone()
        changed_o[0, 0] += 0.5

        with_embedding = det_stats.Stats()
        with_embedding.add("embed", -1, embedding, base)
        with_embedding.add("o", 0, changed_o, self.original)
        only_o = det_stats.Stats()
        only_o.add("o", 0, changed_o, self.original)
        self.assertEqual(with_embedding.finish()[1], only_o.finish()[1])

        tiny_change = det_stats.Stats()
        tiny_change.add("down", 0, tiny, base)
        d2 = tiny_change.finish()[1]
        self.assertGreater(d2["norm"], 0.0)


if __name__ == "__main__":
    unittest.main()
