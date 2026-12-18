import hashlib
import json
import shlex
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from detector import det_eval as d


def digest(x):
    return hashlib.sha256(x.encode()).hexdigest()


def fixture():
    rows = []
    for fi, f in enumerate(d.FAMILIES):
        for v, series in [("O", -1)] + [(v, s) for v in ("P", "A", "S", "RA", "RS") for s in range(3)]:
            y = d.LABEL[v]
            rows.append(
                {
                    "family": f,
                    "variant": v,
                    "series": series,
                    "sha256": digest(f"{fi}-{v}-{series}"),
                    "d1": {
                        "rms_embed": float(y) + fi * 0.01,
                        "rms_o": float(y),
                        "rms_down": float(y),
                        "zero_frac": float(y) * 0.01,
                        "stable_rank_norm": 0.1,
                        "spectral_entropy_norm": 0.2,
                        "spectral_concentration": 0.3,
                        "neighbor_alignment": 0.4,
                    },
                    "d2": {"zhao": 1.0 if v == "O" else (0.2 if y else 0.8), "norm": float(y)},
                }
            )
    return rows


class DetectorEvalTests(unittest.TestCase):
    def test_public_commands(self):
        root = Path(__file__).resolve().parents[1]
        self.assertEqual(root, d.ROOT)
        plan = subprocess.check_output(
            ["bash", str(root / "scripts/detector.sh"), "--dry-run", "extract"],
            cwd=root / "tests", text=True,
        )
        commands = [shlex.split(line) for line in plan.splitlines()]
        self.assertEqual(len(commands), 16)
        for i, family in enumerate(d.FAMILIES):
            fetch, series, features = commands[1 + 3*i:4 + 3*i]
            self.assertEqual(fetch[:4], ["python", "-m", "detector.det_fetch", family])
            self.assertEqual(series[2:5], ["detector.det_series", "--family", family])
            self.assertEqual(features[2:5], ["detector.det_features", "--family", family])

    def test_pack_and_replay(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            (root / "real").mkdir()
            rows = fixture()
            for family in d.FAMILIES:
                group = [r for r in rows if r["family"] == family]
                (root / f"{family}.jsonl").write_text("".join(json.dumps(r) + "\n" for r in group))
                if family in ("llama", "qwen"):
                    extra = [
                        dict(r, series=3, sha256=digest(family + r["variant"]))
                        for r in group if r["variant"] in ("A", "S") and r["series"] == 0
                    ]
                    (root / "real" / f"{family}.jsonl").write_text(
                        "".join(json.dumps(r) + "\n" for r in extra)
                    )
            packed = root / "pack.jsonl"
            out = root / "output"
            cmd = [sys.executable, "-B", "-m", "detector.det_eval", "--features"]
            subprocess.run([*cmd, root, "--pack", packed], cwd=d.ROOT, check=True)
            subprocess.run([*cmd, packed, "--output", out], cwd=d.ROOT, check=True, stdout=subprocess.PIPE)
            report = json.loads((out / "report.json").read_text())
            self.assertEqual(report["n_unique_sha256"], 80)
            self.assertEqual(len(report["folds"]), 22)
            self.assertEqual(report["macro_lofo"]["overall"]["d1_lr"]["n_fpr_R_folds_averaged"], 5)
            self.assertEqual(report["pooled_lofo_auroc"]["d1_lr"], 1.0)
            for f in report["folds"] + list(report["historical"].values()):
                self.assertTrue(set(f["train_sha256s"]).isdisjoint(f["test_sha256s"]))
                self.assertTrue(set(f["train_families"]).isdisjoint(f["test_families"]))
            self.assertEqual(len((out / "folds.jsonl").read_text().splitlines()), 24)
            self.assertEqual(set(report["historical"]), {"llama", "qwen"})
            for fold in report["historical"].values():
                self.assertEqual((fold["train_n"], fold["test_n"]), (64, 2))
            for fold in report["folds"]:
                self.assertTrue(all(r["series"] != 3 for r in fold["individual_scores"]))

    def test_schema_and_split_count(self):
        rows = fixture()
        for f in d.FAMILIES:
            d.validate([r for r in rows if r["family"] == f], f)
        folds = list(d.folds(rows))
        self.assertEqual(len(folds), 22)
        for name, tr, te in folds:
            d.assert_disjoint(name, tr, te)
            if name.startswith("strict:"):
                _, fam, ser = name.split(":")
                self.assertTrue(all(r["family"] != fam and r["series"] != int(ser) for r in tr))
            result = d.fold(name, tr, te)
            self.assertEqual(len(result["individual_scores"]), len(te))

    def test_family_leak_with_distinct_hashes(self):
        rows = fixture()
        train, test = rows[:10], rows[10:16]
        for call in (lambda: d.fold("bad", train, test),
                     lambda: d.lr(train, test, "d1"), lambda: d.lr(train, test, "d2"),
                     lambda: d.threshold(train, test, "norm"), lambda: d.threshold(train, test, "zhao")):
            with self.assertRaisesRegex(ValueError, "family overlap"):
                call()
        with self.assertRaisesRegex(ValueError, "family mask"):
            d.fold("lofo:llama", rows[:16], rows[16:32])

    def test_deterministic_fit_and_baseline(self):
        rows = fixture()
        tr = [r for r in rows if r["family"] != "llama"]
        te = [r for r in rows if r["family"] == "llama"]
        self.assertEqual(d.lr(tr, te, "d1").tolist(), d.lr(tr, te, "d1").tolist())
        self.assertGreater(d.threshold(tr, te, "zhao"), 0)
        result = d.fold("test", tr, te)
        self.assertEqual(len(result["d1_lr"]["confusion_tn_fp_fn_tp"]), 4)
        self.assertEqual(len(result["individual_scores"]), len(te))
        self.assertEqual(
            set(result["individual_scores"][0]["scores"]),
            {"d1_lr", "d2_lr", "d1_zero_frac_lr", "d2_zhao", "d2_norm"},
        )
        self.assertIn("target", result["individual_scores"][0])
        self.assertIn("S_vs_RS", result["d1_lr"]["contrasts"])

    def test_historical_fold_and_individual_oof(self):
        rows = fixture()
        train = [r for r in rows if r["family"] != "llama"]
        hist = []
        for v in ("A", "S"):
            hist.append(
                {
                    "family": "llama",
                    "variant": v,
                    "series": 3,
                    "sha256": digest(f"history-{v}-{len(hist)}"),
                    "d1": {
                        "rms_embed": float(d.LABEL[v]),
                        "rms_o": float(d.LABEL[v]),
                        "rms_down": float(d.LABEL[v]),
                        "zero_frac": float(d.LABEL[v]) * 0.01,
                        "stable_rank_norm": 0.1,
                        "spectral_entropy_norm": 0.2,
                        "spectral_concentration": 0.3,
                        "neighbor_alignment": 0.4,
                    },
                    "d2": {"zhao": 0.2 if d.LABEL[v] else 0.8, "norm": float(d.LABEL[v])},
                }
            )
        d.validate(hist, "llama", hist=True)
        self.assertEqual(
            set(hist[0]["d1"]),
            {
                "rms_embed",
                "rms_o",
                "rms_down",
                "zero_frac",
                "stable_rank_norm",
                "spectral_entropy_norm",
                "spectral_concentration",
                "neighbor_alignment",
            },
        )
        self.assertEqual(set(hist[0]["d2"]), {"zhao", "norm"})
        result = d.fold("historical:llama", train, hist)
        self.assertEqual(len(result["individual_scores"]), 2)
        self.assertEqual({x["variant"] for x in result["individual_scores"]}, {"A", "S"})
        self.assertEqual({x["series"] for x in result["individual_scores"]}, {3})
        with self.assertRaisesRegex(ValueError, "expected 2 rows"):
            d.validate(hist + hist, "llama", hist=True)
        duplicate_a = dict(hist[0], sha256=digest("duplicate-A-hash"))
        with self.assertRaisesRegex(ValueError, "exactly one A and one S"):
            d.validate([hist[0], duplicate_a], "llama", hist=True)

    def test_train_test_hash_overlap_rejected(self):
        rows = fixture()
        with self.assertRaisesRegex(ValueError, "SHA-256 overlap"):
            d.assert_disjoint("regression", rows[:1], [dict(rows[0])])

    def test_duplicate_hash_rejected(self):
        rows = fixture()
        rows[1]["sha256"] = rows[0]["sha256"]
        with self.assertRaisesRegex(ValueError, "duplicate checkpoint hash"):
            d.check_hashes(rows)

    def test_compact_replay_input(self):
        data = fixture()
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "input.jsonl"

            def load():
                path.write_text("".join(json.dumps(row) + "\n" for row in data))
                return d.load_features(path)

            self.assertEqual(load(), (data, {}))
            for family in ("llama", "qwen"):
                for variant in ("A", "S"):
                    row = next(r for r in data if r["family"] == family and r["variant"] == variant)
                    data.append(dict(row, series=3, sha256=digest(family + variant)))
            pilot, real = load()
            self.assertEqual(len(pilot), 80)
            self.assertEqual(sum(map(len, real.values())), 4)
            data[0]["d1"]["seed"] = 42
            with self.assertRaisesRegex(ValueError, "feature schema"):
                load()
            del data[0]["d1"]["seed"]
            data[0]["prompt"] = "unexpected"
            with self.assertRaisesRegex(ValueError, "row schema"):
                load()
            del data[0]["prompt"]
            data.pop()
            with self.assertRaises(ValueError):
                load()


if __name__ == "__main__":
    unittest.main()
