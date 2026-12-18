"""CPU-only D1 scoring with synthetic HF weights and no reference checkpoint."""

import json
import subprocess
import sys
import tempfile
import unittest
from importlib.util import find_spec
from pathlib import Path
from unittest.mock import patch

if find_spec("torch") is None or find_spec("safetensors") is None:
    raise unittest.SkipTest("optional weight dependencies missing")

import torch
from safetensors.torch import save_file

from detector import predict
from detector.det_eval import ROOT, lr
from detector.det_stats import Stats
from tests.test_det_eval import digest, fixture


class PredictTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        root = Path(tmp.name)
        self.model = root / "model"
        self.model.mkdir()
        self.config = self.model / "config.json"
        self.config.write_text(json.dumps({"model_type": "qwen2", "hidden_size": 8, "num_hidden_layers": 1}))
        self.index = self.model / "model.safetensors.index.json"
        self.weights = self.model / "model.safetensors"
        self.tensors = {
            "model.embed_tokens.weight": torch.arange(128).reshape(16, 8).half(),
            "model.layers.0.self_attn.o_proj.weight": torch.eye(8).bfloat16(),
            "model.layers.0.mlp.down_proj.weight": torch.arange(96).reshape(8, 12).bfloat16(),
        }
        save_file(self.tensors, self.weights)
        self.rows = fixture()
        extras = [
            dict(r, series=3, sha256=digest("extra" + r["sha256"]))
            for r in self.rows if r["family"] in ("llama", "qwen")
            and r["variant"] in ("A", "S") and r["series"] == 0
        ]
        self.features = root / "features.jsonl"
        self.features.write_text("".join(json.dumps(r) + "\n" for r in self.rows + extras))

    def test_cli_matches_lofo(self):
        output = subprocess.check_output(
            [sys.executable, "-B", "-m", "detector.predict", self.model, "--features", self.features],
            cwd=ROOT, text=True,
        )
        result = json.loads(output)
        stats = Stats()
        for kind, raw in zip(("embed", "o", "down"), self.tensors.values(), strict=True):
            matrix = (raw.T if kind == "embed" else raw).bfloat16()
            stats.add(kind, -1 if kind == "embed" else 0, matrix, matrix)
        train = [r for r in self.rows if r["family"] != "qwen"]
        score = lr(train, [{"d1": stats.finish()[0], "family": "qwen", "sha256": digest("new")}], "d1")[0]
        self.assertEqual(result["excluded_family"], "qwen")
        self.assertEqual(result["train_n"], 64)
        self.assertAlmostEqual(result["decision_function"], score)
        self.assertEqual(result["threshold"], 0)
        self.assertEqual(result["prediction"], int(score >= 0))

    def test_indexed_and_no_historical_training(self):
        mapping = {}
        for i, (key, value) in enumerate(self.tensors.items()):
            mapping[key] = f"part-{i}.safetensors"
            save_file({key: value}, self.model / mapping[key])
        self.index.write_text(json.dumps({"weight_map": mapping}))
        with patch.object(predict, "lr", return_value=[0.0]) as fit:
            result = predict.predict(self.model, self.features)
        self.assertEqual(result["prediction"], 1)
        train, test, block = fit.call_args.args
        self.assertEqual(train, [r for r in self.rows if r["family"] != "qwen"])
        self.assertEqual(block, "d1")
        self.assertEqual(set(test[0]), {"d1", "family", "sha256"})
        train[0]["sha256"] = test[0]["sha256"]
        with patch.object(predict, "load_features", return_value=(train, {})):
            with self.assertRaisesRegex(ValueError, "SHA-256 overlap"):
                predict.predict(self.model, self.features)

    def test_rejects_external_shards(self):
        link = self.model / "link.safetensors"
        link.symlink_to(self.features)
        for name in ("../outside.safetensors", "/tmp/outside.safetensors", link.name, "model.bin"):
            with self.subTest(name=name):
                self.index.write_text(json.dumps({"weight_map": dict.fromkeys(self.tensors, name)}))
                with self.assertRaises(ValueError):
                    predict.predict(self.model, self.features)

    def test_rejects_symlinks_before_read(self):
        for path in (self.weights, self.index, self.config):
            with self.subTest(name=path.name):
                external = self.model.parent / path.name
                if path.exists():
                    path.rename(external)
                path.symlink_to(external)
                with self.assertRaisesRegex(ValueError, "regular local file"):
                    predict.predict(self.model, self.features)
                path.unlink()
                if external.exists():
                    external.rename(path)

    def test_rejects_unknown_architecture(self):
        self.config.write_text('{"model_type":"unknown"}')
        with self.assertRaisesRegex(ValueError, "model_type"):
            predict.predict(self.model, self.features)
