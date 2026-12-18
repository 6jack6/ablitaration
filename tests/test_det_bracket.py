"""CPU tests for norm-bracketed random orthoprojection features."""

from __future__ import annotations

import json
import math
import tempfile
import unittest
from importlib.util import find_spec
from pathlib import Path

import numpy as np

if find_spec("torch") is None or find_spec("safetensors") is None:
    raise unittest.SkipTest("optional weight dependencies missing")

import torch
from safetensors.torch import save_file

from detector import (
    D1_KEYS,
    D2_KEYS,
    FAMILIES,
    MODEL_DIRS,
    det_features,
    det_series,
    det_stats,
)
from detector import det_bracket as db


class BracketTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.addClassCleanup(torch.set_num_threads, torch.get_num_threads())
        torch.set_num_threads(1)

    def test_gram_median_matches_stats_even_count_average(self):
        grams = {
            ("o", 0): torch.diag(torch.tensor([0.04, 0.96])),
            ("down", 0): torch.diag(torch.tensor([0.16, 0.84])),
        }
        units = torch.tensor([[1.0, 0.0]])
        score = db._gram_scores(units, grams, (("o", 0), ("down", 0)))
        self.assertAlmostEqual(float(score.item()), 0.3, places=6)

    def test_unit_seed_generation_is_deterministic(self):
        a = db._unit_batch(
            64, 7, torch.Generator().manual_seed(12), torch.device("cpu")
        )
        b = db._unit_batch(
            64, 7, torch.Generator().manual_seed(12), torch.device("cpu")
        )
        self.assertTrue(torch.equal(a, b))
        self.assertTrue(
            torch.allclose(
                torch.linalg.vector_norm(a, dim=1), torch.ones(64), atol=1e-6
            )
        )

    def test_bisection_fallback_builds_unit_mixtures_across_energy(self):
        gram = torch.diag(torch.tensor([0.02, 0.10, 0.30, 0.58]))
        grams = {("o", 0): gram, ("down", 0): gram.clone()}
        extremes = db._extreme_vectors(tuple(grams), grams)
        seed = torch.tensor([0.5, 0.5, 0.5, 0.5])
        seed /= torch.linalg.vector_norm(seed)
        mixed, labels, scores = db._bisection_pool(
            seed, "seed", extremes, 0.2, 0.9, grams, tuple(grams), "fixture", steps=12
        )
        self.assertEqual(len(labels), 4 * 12)
        self.assertEqual(mixed.shape[0], len(labels))
        self.assertTrue(
            torch.allclose(
                torch.linalg.vector_norm(mixed, dim=1),
                torch.ones(len(mixed)),
                atol=1e-6,
            )
        )
        self.assertTrue(torch.isfinite(scores).all())
        self.assertLess(float(scores.min()), float(scores.max()))

        expanded, new_labels, new_scores = db._bisection_pool(
            seed,
            "seed",
            extremes,
            0.2,
            0.9,
            grams,
            tuple(grams),
            "fixture",
            include_endpoints=True,
        )
        self.assertEqual(len(new_labels), 4 * 13)
        self.assertTrue(all(label.endswith("-endpoint") for label in new_labels[::13]))
        self.assertTrue(
            torch.equal(
                expanded[::13],
                torch.stack([-extremes[0], extremes[0], -extremes[1], extremes[1]]),
            )
        )
        self.assertTrue(
            torch.equal(expanded.reshape(4, 13, 4)[:, 1:].reshape(-1, 4), mixed)
        )
        torch.testing.assert_close(
            new_scores, db._gram_scores(expanded, grams, tuple(grams))
        )

    def test_median_pool_moves_in_both_directions(self):
        gram = torch.diag(torch.tensor([0.1, 0.9]))
        grams = {("o", 0): gram}
        seeds = torch.tensor([[0.6, 0.8], [0.8, 0.6]])
        initial = db._gram_scores(seeds, grams, tuple(grams))
        for side, sign in (("low", -1), ("high", 1)):
            pool, labels, scores = db._median_optimize_pool(
                seeds, ["a", "b"], grams, tuple(grams), side
            )
            self.assertEqual(len(set(labels)), 40)
            torch.testing.assert_close(pool.norm(dim=1), torch.ones(40))
            torch.testing.assert_close(
                scores, db._gram_scores(pool, grams, tuple(grams))
            )
            self.assertTrue(((scores[-2:] - initial) * sign > 0).all())

    def test_only_olmo_and_granite_optimize_when_mean_extremes_miss(self):
        # The outlier moves the mean's top eigenvector to axis 4.
        # Only moving toward axis 2 raises the median above the target.
        energies = [[5, 51, 38, 6], [5, 51, 38, 6], [1, 1, 1, 97]]
        matrices = [
            ("o", i, torch.diag(torch.tensor(e).sqrt()).to(torch.bfloat16))
            for i, e in enumerate(energies)
        ]
        grams = {
            (kind, layer): (w.float() @ w.float().T) / w.float().square().sum()
            for kind, layer, w in matrices
        }
        candidates = torch.tensor([[0.0, 0.6, 0.8, 0.0]])
        scores = db._gram_scores(candidates, grams, tuple(grams))
        target = {"mode": "A", "series": 0, "target": 0.67}
        for family in FAMILIES:
            with self.subTest(family=family):
                args = (
                    family,
                    target,
                    "high",
                    candidates,
                    ["seed"],
                    scores,
                    grams,
                    matrices,
                    set(grams),
                    set(),
                    1.05,
                    set(),
                    {},
                )
                if family in ("olmo", "granite"):
                    label, _, row = db._select_one(*args)
                    self.assertTrue(label.startswith("median-seed-step-"))
                    self.assertGreater(row["d2"]["norm"], target["target"])
                else:
                    with self.assertRaisesRegex(RuntimeError, "strictly bracketed"):
                        db._select_one(*args)

    def test_select_one_uses_gram_mixture_fallback_when_random_pool_misses(self):
        strengths = torch.tensor([1.00, 1.05, 1.10, 1.15], dtype=torch.float32)
        matrix = strengths[:, None].repeat(1, 128).to(torch.bfloat16)
        embedding = matrix.clone()
        grams = {
            ("o", 0): (matrix.float() @ matrix.float().T)
            / matrix.float().square().sum()
        }
        matrices = [("embed", -1, embedding), ("o", 0, matrix)]
        target_stats = det_stats.Stats()
        target_stats.add(
            "o",
            0,
            det_features._project_bf16(matrix, torch.tensor([0.0, 1.0, 0.0, 0.0])),
            matrix,
        )
        target = {"mode": "A", "series": 0, "target": target_stats.finish()[1]["norm"]}
        candidates = torch.tensor([[0.0, 0.0, 0.0, 1.0]])
        score = db._gram_scores(candidates, grams, (("o", 0),))
        used_labels, used_hashes = set(), set()
        label, direction, record = db._select_one(
            "mistral",
            target,
            "low",
            candidates,
            ["only-high-random-seed"],
            score,
            grams,
            matrices,
            {("o", 0)},
            used_labels,
            0.94,
            used_hashes,
            {},
        )
        self.assertTrue(label.startswith("mix-mistral-A0-low-"))
        self.assertTrue(
            torch.allclose(
                torch.linalg.vector_norm(direction), torch.tensor(1.0), atol=1e-6
            )
        )
        self.assertTrue(db._norm_in_band(record["d2"]["norm"], target["target"], "low"))
        self.assertIn(record["sha256"], used_hashes)

    def _fixture(self, root, family):
        model = root / MODEL_DIRS[family]
        model.mkdir(parents=True)
        config = {"hidden_size": 4, "num_hidden_layers": 2}
        (model / "config.json").write_text(json.dumps(config))
        generator = torch.Generator().manual_seed(100 + FAMILIES.index(family))

        def matrix():
            strengths = torch.tensor([1.0, 1.05, 1.10, 1.15])
            noise = torch.randn((4, 128), generator=generator)
            return (strengths[:, None] + 0.1 * noise).to(torch.bfloat16)

        weights = {"model.embed_tokens.weight": matrix().T.contiguous()}
        for layer in range(2):
            for suffix in ("self_attn.o_proj", "mlp.down_proj"):
                weights[f"model.layers.{layer}.{suffix}.weight"] = matrix()
        save_file(weights, str(model / "model.safetensors"))
        output = root / "results/detector"
        directions = np.eye(4, dtype=np.float32)[[0, 1, 2]]
        masks = np.array([[True, False], [False, True], [True, False]])
        det_series.atomic_npz(output / "series" / f"{family}.npz", directions, masks)
        base = det_features.run_family(root, family)
        path = output / "features" / f"{family}.jsonl"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("".join(json.dumps(row) + "\n" for row in base))
        return path, base

    def test_all_families_add_60_controls_to_80_baselines(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            originals, controls = [], []
            for family in FAMILIES:
                with self.subTest(family=family):
                    path, base = self._fixture(root, family)
                    before = path.read_bytes()
                    rows = db.run_family(root, family, candidate_count=128)
                    self.assertEqual(path.read_bytes(), before)
                    output = root / "results/detector/bracket" / f"{family}.jsonl"
                    self.assertEqual(
                        [json.loads(line) for line in output.read_text().splitlines()],
                        rows,
                    )
                    with self.assertRaises(FileExistsError):
                        db.run_family(root, family)
                    originals.extend(base)
                    controls.extend(rows)
                    norms = {
                        (r["variant"], r["series"]): r["d2"]["norm"]
                        for r in base + rows
                    }
                    self.assertEqual(len(norms), 28)
                    for mode in ("A", "S"):
                        for series in range(3):
                            target = norms[mode, series]
                            self.assertLess(norms[f"R{mode}_low", series], target)
                            self.assertGreater(norms[f"R{mode}_high", series], target)
                    for row in rows:
                        self.assertEqual(row["family"], family)
                        self.assertEqual(set(row), set(base[0]))
                        self.assertEqual(set(row["d1"]), set(D1_KEYS))
                        self.assertEqual(set(row["d2"]), set(D2_KEYS))
                        self.assertTrue(
                            all(
                                math.isfinite(v)
                                for v in (*row["d1"].values(), *row["d2"].values())
                            )
                        )
            self.assertEqual(len(originals), 80)
            self.assertEqual(len(controls), 60)
            self.assertEqual(len({row["sha256"] for row in originals + controls}), 140)

    def test_incomplete_baseline_rejected_before_output(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            path, base = self._fixture(root, "mistral")
            for variant in ("O", "P"):
                path.write_text(
                    "".join(
                        json.dumps(row) + "\n"
                        for row in base
                        if row["variant"] != variant
                    )
                )
                with self.assertRaisesRegex(ValueError, "expected 16 rows"):
                    db.run_family(root, "mistral")
            self.assertFalse((root / "results/detector/bracket/mistral.jsonl").exists())


if __name__ == "__main__":
    unittest.main()
