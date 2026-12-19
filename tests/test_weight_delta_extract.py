"""CPU checks for the D1 BF16 delta extraction."""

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

from detector import weight_delta_extract as de


class WeightDeltaTests(unittest.TestCase):
    def setUp(self):
        self.addCleanup(torch.set_num_threads, torch.get_num_threads())
        torch.set_num_threads(1)

    def test_fp32_delta(self):
        w = torch.eye(8, dtype=torch.bfloat16)
        edited = w.clone()
        edited[0, 0] = 1 / 1024
        item = de.measure(w, edited, "o", 0)
        self.assertEqual(item[0], (1 - 1 / 1024) / 8)
        self.assertEqual(item[1], 63 / 64)
        self.assertIsNone(de.measure(w, w.clone(), "o", 0))
        with self.assertRaises(TypeError):
            de.measure(w.float(), edited, "o", 0)

    def test_means_and_gaps(self):
        w = torch.eye(8, dtype=torch.bfloat16)
        parts = {}
        ref = de.det_stats.Stats()
        for kind, layer in [
            ("embed", -1),
            ("down", 0),
            ("o", 0),
            ("o", 1),
            ("o", 2),
            ("o", 3),
        ]:
            d = torch.zeros_like(w)
            d[0] = 1
            if kind == "o" and layer == 2:
                d.zero_()
            else:
                ref.add(kind, layer, d)
            parts[kind, layer] = de.measure(w, w + d, kind, layer)
        out = de.aggregate(parts, 1.0)
        self.assertEqual(out["changed"], ref.finish_d1())
        self.assertAlmostEqual(out["all"]["neighbor_alignment"], 1 / 3, places=5)
        self.assertAlmostEqual(out["all"]["zero_frac"], (5 * 0.875 + 1) / 6)
        self.assertAlmostEqual(out["all"]["rms_o"], 0.75 * out["changed"]["rms_o"])
        self.assertEqual(out["all"]["rms_embed"], out["changed"]["rms_embed"])
        parts["o", 1] = None
        self.assertEqual(de.aggregate(parts, 1.0)["changed"]["neighbor_alignment"], 0.0)
        with self.assertRaises(ValueError):
            de.aggregate(parts, 0.3)

    @unittest.skipUnless(find_spec("safetensors"), "requires safetensors")
    def test_full_replay(self):
        import numpy as np
        from safetensors.torch import save_file

        from detector import MODEL_DIRS, det_bracket, det_series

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
                return (x + 0.1 * torch.randn(4, width, generator=gen)).bfloat16()

            weights = {"model.embed_tokens.weight": matrix(9000).T.contiguous()}
            for i in range(2):
                for name in ("self_attn.o_proj", "mlp.down_proj"):
                    weights[f"model.layers.{i}.{name}.weight"] = matrix(128)
            save_file(weights, str(model / "model.safetensors"))
            out = root / "results/detector"
            det_series.atomic_npz(
                out / "series/mistral.npz",
                np.eye(4, dtype=np.float32)[:3],
                np.array([[True, False], [False, True], [True, False]]),
            )
            base = de.df.run_family(root, family)
            (out / "features").mkdir()
            (out / "features/mistral.jsonl").write_text(
                "".join(json.dumps(r) + "\n" for r in base)
            )
            log = io.StringIO()
            with contextlib.redirect_stdout(log):
                controls = det_bracket.run_family(root, family)
            with self.assertRaisesRegex(ValueError, "logged"):
                de.extract(root, family, "cpu")
            (root / "logs").mkdir()
            (root / "logs/det-bracket-test.log").write_text(log.getvalue())
            with contextlib.redirect_stdout(io.StringIO()):
                rows = de.extract(root, family, "cpu")
            self.assertEqual(len(rows), 22)
            expected = {
                r["sha256"] for r in base + controls if r["variant"] not in ("RA", "RS")
            }
            self.assertEqual({r["sha256"] for r in rows}, expected)
            for r in rows:
                self.assertEqual(
                    set(r), {"family", "sha256", "variant", "series", "all", "changed"}
                )
                for name in ("all", "changed"):
                    self.assertEqual(set(r[name]), set(de.D1_KEYS))
                    self.assertTrue(all(math.isfinite(v) for v in r[name].values()))
                if r["variant"] == "O":
                    self.assertEqual(r["changed"], dict.fromkeys(de.D1_KEYS, 0.0))
                    self.assertEqual(r["all"], r["changed"] | {"zero_frac": 1.0})
                if r["variant"] == "S":
                    self.assertEqual(r["changed"]["neighbor_alignment"], 0.0)
                    self.assertAlmostEqual(
                        r["all"]["rms_down"], 0.5 * r["changed"]["rms_down"]
                    )
                    a = next(
                        x
                        for x in rows
                        if x["variant"] == "A" and x["series"] == r["series"]
                    )
                    self.assertGreater(a["all"]["rms_embed"], 0.0)
                    self.assertEqual(a["all"]["rms_embed"], r["all"]["rms_embed"])
