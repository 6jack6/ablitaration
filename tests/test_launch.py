"""Validate the public workflow without loading weights or invoking CUDA."""

import shlex
import subprocess
import unittest
from pathlib import Path

from study import analysis, experiment, quality
from study.protocol import holdout, selection, splits, splits_v2

ROOT = Path(__file__).resolve().parents[1]


class LaunchTests(unittest.TestCase):
    def test_paths(self):
        for module in (analysis, experiment, quality, holdout, selection, splits, splits_v2):
            self.assertEqual(module.ROOT, ROOT)
        self.assertEqual(experiment.SPLITS["balanced"], splits_v2.OUT / "train.jsonl")
        self.assertEqual(experiment.SPLITS["holdout"], holdout.OUT / "holdout.jsonl")

    def test_plan(self):
        plan = subprocess.check_output(
            ["bash", str(ROOT / "scripts/run.sh"), "--dry-run", "all"],
            cwd=ROOT / "tests",
            text=True,
        )
        commands = [shlex.split(line) for line in plan.splitlines()]
        self.assertEqual(sum(cmd[0] == "hf" for cmd in commands), 4)
        self.assertEqual(sum(cmd[0] == "lm_eval" for cmd in commands), 9)
        self.assertEqual(commands[-1], ["python", "-m", "study.quality"])
        generated = []
        judged = []
        built = set()
        for cmd in commands:
            if cmd[1:3] != ["-m", "study.experiment"]:
                continue
            stage, family, *args = cmd[3:]
            self.assertIn(family, selection.MODEL_PATHS)
            if stage == "build":
                self.assertIn(args[0], experiment.VARIANTS)
                built.add((family, args[0]))
            elif stage in {"judge", "generate"}:
                variant, split = args
                if variant != "original":
                    self.assertIn((family, variant), built)
                self.assertIn(split, experiment.SPLITS)
                (generated if stage == "generate" else judged).append((family, variant, split))
            else:
                self.assertEqual(stage, "select")
        self.assertEqual(len(built), 16)
        expected = [
            (family, variant, split)
            for family in selection.MODEL_PATHS
            for variant in experiment.VARIANTS
            for split in experiment.SPLITS
            if variant == "original" or split == "test" or (variant, split) == ("full2", "holdout")
        ]
        self.assertCountEqual(generated, expected)
        self.assertEqual(judged, generated)
