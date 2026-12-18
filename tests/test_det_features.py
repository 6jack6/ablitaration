"""CPU synthetic and integration tests for streamed detector variants."""

from __future__ import annotations

import math
import unittest
from importlib.util import find_spec
from unittest.mock import Mock

import numpy as np

if find_spec("torch") is None or find_spec("safetensors") is None:
    raise unittest.SkipTest("optional weight dependencies missing")
import torch

torch.set_num_threads(1)

from detector import det_features as df
from detector import det_stats


class MockStats:
    """Minimal Stats fixture for orchestration checks independent of D1/D2 math."""

    def __init__(self):
        self.calls = []
        self.edited_l1 = self.delta_sq = self.original_sq = 0.0
        self.equal = self.total = 0

    def add(self, kind, layer, edited, original):
        assert edited.dtype == original.dtype == torch.bfloat16
        assert edited.ndim == original.ndim == 2
        self.calls.append((kind, layer))
        a, b = edited.float(), original.float()
        self.edited_l1 += float(a.abs().sum())
        self.delta_sq += float((a - b).square().sum())
        self.original_sq += float(b.square().sum())
        self.equal += int((edited == original).sum())
        self.total += edited.numel()

    def finish(self):
        norm = math.sqrt(self.delta_sq / max(self.original_sq, 1e-30))
        return {"edited_l1": float(self.edited_l1)}, {
            "zhao": float(self.equal / self.total),
            "norm": float(norm),
        }


def synthetic_case():
    """Fixture: three unit directions, three masks and a complete 2-layer target set."""
    hidden, layers, width = 8, 2, 32
    raw = np.arange(1, 3 * hidden + 1, dtype=np.float32).reshape(3, hidden)
    directions = (raw / np.linalg.norm(raw, axis=1, keepdims=True)).astype(np.float32)
    masks = np.array([[True, False], [False, True], [True, False]], dtype=np.bool_)
    gen = torch.Generator().manual_seed(314159)
    matrices = [("embed", -1, torch.randn(hidden, width, generator=gen).to(torch.bfloat16))]
    for layer in range(layers):
        for kind in ("o", "down"):
            matrices.append((kind, layer, torch.randn(hidden, width, generator=gen).to(torch.bfloat16)))
    return directions, masks, matrices


class DetectorFeatureTests(unittest.TestCase):
    def test_all_variants_stream_every_matrix_through_mock_fixture(self):
        directions, masks, matrices = synthetic_case()
        created = []

        def make_stats():
            obj = MockStats()
            created.append(obj)
            return obj

        stats_factory = Mock(side_effect=make_stats)
        records = df.collect_family("llama", iter(matrices), directions, masks, stats_factory)
        self.assertEqual(len(records), 16)
        self.assertEqual(len({r["sha256"] for r in records}), 16)
        self.assertEqual(stats_factory.call_count, 16)
        self.assertEqual(len(created), 16)
        self.assertTrue(all(len(obj.calls) == len(matrices) for obj in created))
        self.assertEqual(
            [(r["variant"], r["series"]) for r in records],
            [(s["variant"], s["series"]) for s in df._variants()],
        )
        self.assertTrue(
            all(set(r) == {"family", "variant", "series", "d1", "d2", "sha256"} for r in records)
        )
        self.assertTrue(all(r["family"] == "llama" and len(r["sha256"]) == 64 for r in records))
        self.assertTrue(
            all(
                type(x) is float and math.isfinite(x)
                for r in records
                for group in (r["d1"], r["d2"])
                for x in group.values()
            )
        )
        self.assertEqual(records[0]["d2"], {"zhao": 1.0, "norm": 0.0})

    def test_integration_with_real_stats_on_cpu_synthetic_matrices(self):
        directions, masks, matrices = synthetic_case()
        records = df.collect_family("qwen", iter(matrices), directions, masks, det_stats.Stats)
        self.assertEqual(len(records), 16)
        for record in records:
            self.assertEqual(set(record["d1"]), set(det_stats.D1_KEYS))
            self.assertEqual(set(record["d2"]), set(det_stats.D2_KEYS))
            self.assertTrue(
                all(math.isfinite(x) for x in (*record["d1"].values(), *record["d2"].values()))
            )
        self.assertEqual(records[0]["d2"], {"zhao": 1.0, "norm": 0.0})

    def test_fp16_sources_convert_once_to_bf16_without_mutation(self):
        source = torch.randn(7, 19, dtype=torch.float16)
        parent = source.clone()
        counts = {}
        converted = df._to_bf16(source, counts)
        self.assertEqual(converted.dtype, torch.bfloat16)
        self.assertTrue(torch.equal(converted, source.to(torch.bfloat16)))
        self.assertTrue(torch.equal(source, parent))
        self.assertEqual(counts, {"float16_to_bfloat16": 1})
        already_bf16 = df._to_bf16(converted, counts)
        self.assertIs(already_bf16, converted)
        self.assertEqual(counts, {"float16_to_bfloat16": 1, "bfloat16": 1})

    def test_control_direction_is_unit_and_selective_scope_matches_mask(self):
        directions, masks, matrices = synthetic_case()
        random_units = {
            (v, s): df._random_unit(8, "llama", v, s, torch.device("cpu"))
            for v in ("RA", "RS")
            for s in range(3)
        }
        self.assertTrue(
            all(abs(float(torch.linalg.vector_norm(u)) - 1.0) < 1e-6 for u in random_units.values())
        )
        o_matrix = next(t for k, l, t in matrices if k == "o" and l == 1)
        self.assertTrue(
            torch.equal(
                df._edited(
                    {"variant": "S", "series": 0},
                    "llama",
                    "o",
                    1,
                    o_matrix,
                    directions,
                    masks,
                    random_units,
                ),
                o_matrix,
            )
        )
        self.assertTrue(
            torch.equal(
                df._edited(
                    {"variant": "RS", "series": 0},
                    "llama",
                    "o",
                    1,
                    o_matrix,
                    directions,
                    masks,
                    random_units,
                ),
                o_matrix,
            )
        )
        self.assertFalse(
            torch.equal(
                df._edited(
                    {"variant": "A", "series": 0},
                    "llama",
                    "o",
                    1,
                    o_matrix,
                    directions,
                    masks,
                    random_units,
                ),
                o_matrix,
            )
        )
        self.assertFalse(
            torch.equal(
                df._edited(
                    {"variant": "RA", "series": 0},
                    "llama",
                    "o",
                    1,
                    o_matrix,
                    directions,
                    masks,
                    random_units,
                ),
                o_matrix,
            )
        )

    def test_pruning_uses_exact_counts_and_preserves_parent(self):
        matrix = torch.arange(1, 2049, dtype=torch.float32).reshape(16, 128).to(torch.bfloat16)
        parent = matrix.clone()
        for ratio in df.RATIOS:
            edited = df._prune_bf16(matrix, ratio)
            expected = max(1, round(matrix.numel() * ratio))
            self.assertEqual(int((edited != matrix).sum()), expected)
            self.assertEqual(int((edited == 0).sum()), expected)
            self.assertTrue(torch.equal(matrix, parent))

    def test_projection_rounds_once_and_chunking_is_equivalent(self):
        matrix = torch.arange(1, 8 * 32 + 1, dtype=torch.float32).reshape(8, 32).to(torch.bfloat16)
        unit = torch.tensor([1, -1, 2, -2, 3, -3, 4, -4], dtype=torch.float32)
        unit /= torch.linalg.vector_norm(unit)
        projected = df._project_bf16(matrix, unit, chunk_cols=7)
        source = matrix.float()
        expected = (source - unit[:, None] * (unit[:, None] * source).sum(0)[None, :]).to(
            torch.bfloat16
        )
        self.assertEqual(projected.dtype, torch.bfloat16)
        self.assertEqual(projected.shape, matrix.shape)
        self.assertTrue(torch.equal(projected, expected))

    def test_bad_series_and_missing_targets_are_rejected(self):
        directions, masks, matrices = synthetic_case()
        with self.assertRaisesRegex(ValueError, "unit vectors"):
            df.collect_family("llama", iter(matrices), directions * 2, masks, MockStats)
        with self.assertRaisesRegex(ValueError, "bool"):
            df.collect_family("llama", iter(matrices), directions, masks.astype(np.int8), MockStats)
        with self.assertRaisesRegex(ValueError, "coverage mismatch"):
            df.collect_family("llama", iter(matrices[:-1]), directions, masks, MockStats)

    def test_bad_tensor_dtype_and_shape_are_rejected(self):
        directions, masks, matrices = synthetic_case()
        wrong = list(matrices)
        wrong[0] = ("embed", -1, wrong[0][2].float())
        with self.assertRaisesRegex(ValueError, "expected BF16"):
            df.collect_family("llama", iter(wrong), directions, masks, MockStats)
        wrong = list(matrices)
        wrong[0] = ("embed", -1, torch.zeros(7, 4, dtype=torch.bfloat16))
        with self.assertRaisesRegex(ValueError, r"expected \[hidden,in\]"):
            df.collect_family("llama", iter(wrong), directions, masks, MockStats)

    def test_real_stats_rows_and_hashes_are_deterministic(self):
        directions, masks, matrices = synthetic_case()
        first = df.collect_family("granite", iter(matrices), directions, masks, det_stats.Stats)
        second = df.collect_family("granite", iter(matrices), directions, masks, det_stats.Stats)
        self.assertEqual(first, second)


class RealLayoutTests(unittest.TestCase):
    def test_layout_and_mask(self):
        import json
        import tempfile
        from pathlib import Path

        from safetensors.torch import save_file

        from detector import MODEL_DIRS, det_real

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for family, selective in det_real.FAMILY.items():
                original = {"model.embed_tokens.weight": torch.randn(16, 12).bfloat16()}
                for i in range(4):
                    for key in ("self_attn.o_proj", "mlp.down_proj"):
                        original[f"model.layers.{i}.{key}.weight"] = torch.randn(12, 12).bfloat16()
                for variant, n in (
                    ("original", 0),
                    ("full2", 4),
                    (selective, 2 if family == "llama" else 3),
                ):
                    path = (
                        root / MODEL_DIRS[family]
                        if not n
                        else root / "runs" / family / variant / "weights"
                    )
                    path.mkdir(parents=True)
                    tensors = {
                        k: (w + 1 if n and ("embed" in k or int(k.split(".")[2]) < n) else w)
                        for k, w in original.items()
                    }
                    (path / "config.json").write_text(
                        json.dumps(
                            {
                                "hidden_size": 12,
                                "num_hidden_layers": 4,
                                "model_type": "llama" if family == "llama" else "qwen2",
                            }
                        )
                    )
                    save_file(tensors, path / "model.safetensors")
                    if variant != "full2":
                        (path / "model.safetensors.index.json").write_text(
                            json.dumps({"weight_map": dict.fromkeys(tensors, "model.safetensors")})
                        )
                rows, changed, total = det_real.run(root, family)
                self.assertEqual(changed, {"A": total, "S": 5 if family == "llama" else 7})
                self.assertEqual([r["series"] for r in rows], [3, 3])
                save_file(original, path / "model.safetensors")
                with self.assertRaisesRegex(ValueError, "mask"):
                    det_real.run(root, family)


if __name__ == "__main__":
    unittest.main()
