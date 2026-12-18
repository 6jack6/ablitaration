"""CPU checks for the per-layer BF16 delta extraction."""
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
from detector import delta_extract as de


class DeltaTests(unittest.TestCase):
    def setUp(self):
        self.addCleanup(torch.set_num_threads, torch.get_num_threads())
        torch.set_num_threads(1)

    def test_rank_one_and_bf16(self):
        gen = torch.Generator().manual_seed(12)
        w = torch.randn(48, 73, generator=gen).bfloat16()
        direction = torch.nn.functional.normalize(torch.randn(48, generator=gen), dim=0)
        edited = de.df._project_bf16(w, direction)
        (e, h, n), u = de.spectrum(w, edited)
        self.assertLess(de.check_svd(w, edited, e), 1e-5)
        self.assertGreater(de.cosine(direction, u), .999)
        self.assertTrue(0 < h < .1)
        self.assertAlmostEqual(n, float((w.float()-edited.float()).norm()/w.float().norm()), places=6)
        self.assertEqual(de.spectrum(w, w.clone()), ([0., 0., 0.], None))

    def test_entropy_and_cosines(self):
        w = torch.eye(32, dtype=torch.bfloat16)
        (e, h, n), u = de.spectrum(w, torch.zeros_like(w))
        self.assertAlmostEqual(e, 1/32, places=5)
        self.assertAlmostEqual(h, 1., places=5)
        self.assertEqual(n, 1.)
        a = ([e, h, n], u)
        b = ([e, h, n], -u)
        z = ([0., 0., 0.], None)
        parts = {("o", 0): a, ("down", 0): b, ("o", 1): z, ("down", 1): a}
        x, y = de.assemble(parts, 2, 1.)
        self.assertEqual(x["prev_down"], 0.)
        self.assertAlmostEqual(x["pair"], 1., places=5)
        self.assertEqual(y["pair"], 0.)
        self.assertEqual(y["prev_o"], 0.)
        self.assertAlmostEqual(y["prev_down"], 1., places=5)
        with self.assertRaises(ValueError):
            de.assemble(parts, 2, .5)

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
            (model / "config.json").write_text(json.dumps({"hidden_size": 4, "num_hidden_layers": 2}))
            gen = torch.Generator().manual_seed(102)

            def matrix(width):
                x = torch.tensor([1., 1.05, 1.10, 1.15])[:, None]
                return (x + .1 * torch.randn(4, width, generator=gen)).bfloat16()

            weights = {"model.embed_tokens.weight": matrix(9000).T.contiguous()}
            for i in range(2):
                for name in ("self_attn.o_proj", "mlp.down_proj"):
                    weights[f"model.layers.{i}.{name}.weight"] = matrix(128)
            save_file(weights, str(model / "model.safetensors"))
            out = root / "results/detector"
            det_series.atomic_npz(out / "series/mistral.npz", np.eye(4, dtype=np.float32)[:3],
                                  np.array([[True, False], [False, True], [True, False]]))
            base = de.df.run_family(root, family)
            (out / "features").mkdir()
            (out / "features/mistral.jsonl").write_text("".join(json.dumps(r)+"\n" for r in base))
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
            expected = {r["sha256"] for r in base+controls if r["variant"] not in ("RA", "RS")}
            self.assertEqual({r["sha256"] for r in rows}, expected)
            for r in rows:
                self.assertEqual(set(r), {"family", "sha256", "variant", "series", "layers"})
                self.assertEqual(len(r["layers"]), 2)
                for i, layer in enumerate(r["layers"]):
                    self.assertEqual(set(layer), {"o", "down", "pair", "prev_o", "prev_down"})
                    if r["variant"] == "O" or ("S" in r["variant"] and i != r["series"] % 2):
                        self.assertEqual(layer["o"] + layer["down"], [0.] * 6)
                    for k in ("o", "down"):
                        self.assertTrue(all(math.isfinite(v) for v in layer[k]))
