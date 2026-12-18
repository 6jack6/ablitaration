"""Synthetic CPU checks for embedding features and extraction."""

import contextlib
import io
import json
import math
import tempfile
import unittest
from importlib.util import find_spec
from pathlib import Path

if find_spec("torch") is None:
    raise unittest.SkipTest("optional torch dependency missing")

import torch

from detector.fast_stats import stats


class FastStatsTests(unittest.TestCase):
    def setUp(self):
        self.original = torch.tensor([[2, 4, 6], [1, 2, 3]], dtype=torch.bfloat16)
        self.edited = self.original.clone()
        self.edited[0] = 0

    def test_rank_one_edit_has_known_geometry_and_alignment(self):
        result = stats(self.original, self.edited)
        expected = {
            "geom_kurtosis": 1.0,
            "geom_max_abs": 1.0,
            "geom_l1_norm": 1 / math.sqrt(2),
            "geom_top1pct_energy": 1.0,
            "align_cosine": 2 / math.sqrt(5),
            "align_relative_energy": 0.8,
            "align_projection_kurtosis": 1.5,
            "align_projection_max_rms": 3 / math.sqrt(14 / 3),
            "align_abs_coord_row_rms_corr": 1.0,
        }
        self.assertEqual(set(result["d2"]), set(expected))
        for key, value in expected.items():
            self.assertAlmostEqual(result["d2"][key], value, places=6, msg=key)

    def test_d1_uses_edited_only_and_respects_hidden_token_axes(self):
        d1 = stats(self.original, self.edited)["d1"]
        self.assertEqual(d1, stats(self.edited, self.edited)["d1"])
        self.assertEqual(len(d1), 8)
        self.assertAlmostEqual(d1["row_rms_cv"], 1.0)
        self.assertAlmostEqual(d1["row_rms_max_mean"], 2.0)
        self.assertAlmostEqual(d1["col_rms_cv"], math.sqrt(2 / 3) / 2, places=6)
        self.assertAlmostEqual(d1["col_rms_max_mean"], 1.5, places=6)
        self.assertAlmostEqual(d1["col_rms_q95_median"], 1.45, places=6)
        self.assertAlmostEqual(d1["anisotropy"], 2 / math.sqrt(14 / 3), places=6)

    def test_unchanged_and_constant_inputs(self):
        for original in (
            self.original,
            torch.zeros_like(self.original),
            torch.ones_like(self.original),
        ):
            result = stats(original, original)
            self.assertEqual(set(result["d2"].values()), {0.0})
            self.assertTrue(all(math.isfinite(x) for x in result["d1"].values()))

    def test_noncontiguous_and_repeatable(self):
        a, b = self.original.T, self.edited.T
        self.assertEqual(stats(a, b), stats(a.contiguous(), b.contiguous()))

    def test_reject_incompatible_inputs(self):
        for bad in (self.edited.float(), self.edited.T, self.edited[0], None):
            with self.assertRaises(ValueError):
                stats(self.original, bad)

    def test_top_one_percent_rounds_up_and_respects_scale(self):
        original = torch.zeros((101, 3), dtype=torch.bfloat16)
        original[0] = 3
        original[1] = 4
        for scale in (1.0, 1e-12, 1e12):
            result = stats(original * scale, torch.zeros_like(original))
            self.assertAlmostEqual(result["d2"]["geom_top1pct_energy"], 1.0, places=6)
            self.assertAlmostEqual(result["d2"]["align_relative_energy"], 1.0, places=6)


@unittest.skipUnless(
    find_spec("safetensors"), "optional safetensors dependency missing"
)
class FastExtractTests(unittest.TestCase):
    def test_olmo_replay_skips_same_edit_across_series(self):
        from unittest.mock import patch

        from detector import det_bracket, fast_extract

        # Equal norms make the order deterministic. Different labels can describe
        # the very same projection when two series start from the same seed.
        matrix = torch.eye(4, dtype=torch.bfloat16)
        matrices = [("o", 0, matrix), ("down", 0, matrix)]
        grams = {(kind, layer): torch.eye(4) / 4 for kind, layer, _ in matrices}
        pool = torch.eye(4)[:2]
        used_labels, used_hashes = set(), set()

        def choose(series, selected):
            labels = [f"mix-olmo-A{series}-high-seed-max-+1-{step}" for step in (3, 4)]
            label, _, _ = det_bracket._select_one(
                "olmo",
                {"mode": "A", "series": series, "target": 0.47},
                "high",
                pool,
                labels,
                det_bracket._gram_scores(pool, grams, tuple(selected)),
                grams,
                matrices,
                selected,
                used_labels,
                1.06,
                used_hashes,
                {},
            )
            return label

        with patch.object(det_bracket, "_feature_record", fast_extract._fast_record):
            self.assertTrue(choose(0, set(grams)).endswith("+1-3"))
            self.assertTrue(choose(1, set(grams)).endswith("+1-4"))
            self.assertTrue(choose(2, {("o", 0)}).endswith("+1-3"))
        self.assertEqual(len(used_hashes), 3)

    def test_replay_and_resume_on_cpu(self):
        import numpy as np
        from safetensors.torch import save_file

        from detector import (
            MODEL_DIRS,
            det_bracket,
            det_features,
            det_series,
            fast_extract,
        )

        self.addCleanup(torch.set_num_threads, torch.get_num_threads())
        torch.set_num_threads(1)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            family = "mistral"
            model = root / MODEL_DIRS[family]
            model.mkdir(parents=True)
            (model / "config.json").write_text(
                json.dumps({"hidden_size": 4, "num_hidden_layers": 2})
            )
            gen = torch.Generator().manual_seed(102)

            def matrix(width):
                x = torch.tensor([1.0, 1.05, 1.10, 1.15])[:, None]
                return (x + 0.1 * torch.randn((4, width), generator=gen)).to(
                    torch.bfloat16
                )

            embedding = matrix(9000)
            embedding[:, 8192:] = 0.01
            weights = {"model.embed_tokens.weight": embedding.T.contiguous()}
            for layer in range(2):
                for suffix in ("self_attn.o_proj", "mlp.down_proj"):
                    weights[f"model.layers.{layer}.{suffix}.weight"] = matrix(128)
            save_file(weights, str(model / "model.safetensors"))
            output = root / "results/detector"
            det_series.atomic_npz(
                output / "series/mistral.npz",
                np.eye(4, dtype=np.float32)[:3],
                np.array([[True, False], [False, True], [True, False]]),
            )
            base = det_features.run_family(root, family)
            (output / "features").mkdir()
            (output / "features/mistral.jsonl").write_text(
                "".join(json.dumps(r) + "\n" for r in base)
            )
            log = io.StringIO()
            with contextlib.redirect_stdout(log):
                controls = det_bracket.run_family(root, family)
            path = output / "fast/mistral.jsonl"
            rows = fast_extract.replay_family(root, family, "cpu")
            expected = {
                (r["variant"], r["series"]): r["sha256"]
                for r in base + controls
                if r["variant"] not in ("RA", "RS")
            }
            self.assertEqual(len(rows), 22)
            self.assertEqual(
                {(r["variant"], r["series"]): r["sha256"] for r in rows}, expected
            )
            index = {(r["variant"], r["series"]): r for r in rows}
            original = embedding[:, :8192].contiguous()
            for s, ratio in enumerate(det_features.RATIOS):
                edited = det_features._prune_bf16(embedding, ratio)[
                    :, :8192
                ].contiguous()
                self.assertEqual(index["P", s]["d1"], stats(original, edited)["d1"])
            bracket_path = output / "bracket/mistral.jsonl"
            saved = bracket_path.read_text()
            previous = path.read_bytes()
            controls[0]["d2"]["norm"] *= 1.1
            bracket_path.write_text("".join(json.dumps(row) + "\n" for row in controls))
            with self.assertRaisesRegex(ValueError, "actual norm differs"):
                fast_extract.replay_family(root, family, "cpu")
            self.assertEqual(path.read_bytes(), previous)
            bracket_path.write_text(saved)
            (root / "logs").mkdir()
            logfile = root / "logs/det-bracket-mistral.log"
            logfile.write_text(log.getvalue())
            path.write_text("".join(json.dumps(r) + "\n" for r in rows[:5]))
            self.assertEqual(fast_extract.replay_family(root, family, "cpu"), rows)
            logfile.write_text(log.getvalue().replace("seed=", "seed=wrong-"))
            with self.assertRaisesRegex(ValueError, "replay seed"):
                fast_extract.replay_family(root, family, "cpu")
