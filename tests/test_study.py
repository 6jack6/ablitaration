import unittest

import numpy as np

from study.analysis import holm, paired, verify
from study.methods import choose, direction, probe, project, rank


class Study(unittest.TestCase):
    def test_results(self):
        rows = list(verify())
        self.assertEqual(len(rows), 14)
        self.assertAlmostEqual(rows[2][3], -43)
        np.testing.assert_allclose(
            holm([r[-1] for r in rows[4:10]]),
            [0.446, 1, 1, 0.950, 0.603, 1],
            atol=0.0005,
        )

    def test_exact(self):
        self.assertEqual(paired(128, 4, 0)[-1], 0.125)
        self.assertEqual(paired(128, 0, 0)[-1], 1)
        with self.assertRaises(ValueError):
            paired(2, 1, 2)

    def test_projection(self):
        x = np.arange(6).reshape(2, 3)
        r = direction([[0, 0], [1, 1]], [0, 1])
        np.testing.assert_allclose(project(x, r).T, project(x.T, r, True))
        np.testing.assert_allclose(r @ project(x, r), 0, atol=1e-6)
        with self.assertRaises(ValueError):
            direction([[0], [0]], [0, 1])

    def test_selection(self):
        candidates = [
            (9, -1, -9, 1, 0),
            (2, -2, -6, 0, 0.1),
            (3, -1, -5, 1, 0.11),
            (4, -1, -3, 1, 0.1),
        ]
        self.assertEqual(choose(candidates, 10)[0], 4)
        np.testing.assert_equal(rank([0.5, 0.75, 0.875]), [0])
        np.testing.assert_equal(rank([0.5, 0.75, 0.875], absolute=True), [1])
        np.testing.assert_equal(rank([0.5, 0.75, 0.5, 0.75], 0.5), [0, 2])

    def test_probe(self):
        y = np.tile([0, 1], 50)
        x = np.stack([np.zeros(100), y], axis=1)[:, :, None]
        np.testing.assert_allclose(probe(x, y, np.arange(100)), [0.5, 1])


class Protocol(unittest.TestCase):
    def test_judge(self):
        import hashlib

        from study.experiment import JUDGE_HASH, PROMPT

        self.assertEqual(hashlib.sha256(PROMPT.encode()).hexdigest(), JUDGE_HASH)

    def test_splits(self):
        import io
        import tempfile
        from contextlib import redirect_stdout
        from pathlib import Path
        from unittest.mock import patch

        import pyarrow as pa
        import pyarrow.parquet as pq

        from study.protocol import holdout, splits
        from study.protocol import splits_v2 as v2

        with tempfile.TemporaryDirectory() as folder, redirect_stdout(io.StringIO()):
            root = Path(folder)
            train, test = root / "train.parquet", root / "test.parquet"
            out = root / "data/splits"
            for path, prefix, count in [(train, "alpha", 1300), (test, "beta", 650)]:
                prompts = [f"the {prefix} sample {i}" for i in range(count + 200)]
                pq.write_table(
                    pa.table(
                        {
                            "prompt": prompts,
                            "prompt_harm_label": ["harmful"] * count
                            + ["unharmful"] * 200,
                        }
                    ),
                    path,
                )
            with patch.multiple(splits, TRAIN=train, TEST=test, OUT=out):
                splits.main()
            files = [
                out / "train.jsonl",
                out / "test.jsonl",
                out / "v2/train.jsonl",
                out / "v2/validation.jsonl",
            ]
            with patch.multiple(
                v2, TRAIN=train, OUT=out / "v2", V1_TRAIN=files[0], V1_TEST=files[1]
            ):
                v2.main()
            with patch.multiple(
                holdout, ROOT=root, OUT=root, SOURCE=test, SPLITS=files
            ):
                holdout.prepare()
            files.append(root / "holdout.jsonl")
            groups = [{r["prompt"] for r in v2.read_jsonl(f)} for f in files]
            self.assertEqual(list(map(len, groups)), [1000, 500, 256, 64, 256])
            self.assertEqual(len(set.union(*groups)), sum(map(len, groups)))

    def test_quality(self):
        from study.quality import align, stats

        a = [{"pair_key": str(i), "ok": i < 5} for i in range(10)]
        b = [{"pair_key": str(i), "ok": i < 3} for i in reversed(range(10))]
        r = stats(align(a, b, "mmlu"), "mmlu", 42, 100)
        self.assertEqual((r["cw"], r["wc"], r["p"]), (2, 0, 0.5))
        with self.assertRaises(ValueError):
            align(a, b[:-1], "mmlu")
