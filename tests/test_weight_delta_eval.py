import json
import unittest
from unittest.mock import patch

import numpy as np
from sklearn.metrics import balanced_accuracy_score, roc_auc_score

from detector import D1_KEYS
from detector import weight_delta_eval as w


def synthetic(rows):
    return [
        {k: r[k] for k in ("sha256", "family", "variant", "series")}
        | {
            "all": {key: (i + j) / 200 for j, key in enumerate(D1_KEYS)},
            "changed": {key: ((i + j) % 7) / 10 for j, key in enumerate(D1_KEYS)},
        }
        for i, r in enumerate(rows)
    ]


class WeightDeltaTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.rows = w.nl.dataset()
        cls.records = synthetic(cls.rows)
        cls.prepared, cls.columns = w.prepare(cls.rows, cls.records[::-1])

    def test_join_and_columns(self):
        self.assertEqual(len(self.columns), 13)
        for r, source, new in zip(self.prepared, self.rows, self.records, strict=True):
            self.assertEqual(r["D1"], source["signed_d2"])
            self.assertEqual(r["D1+D2"], source["signed_d2_delta"])
            self.assertEqual(len(r["signed8"]), 8)
            for mode in ("all", "changed"):
                self.assertEqual(
                    r[mode + "8"],
                    {"weight_delta_" + k: v for k, v in new[mode].items()},
                )
                self.assertEqual(len(r["D1_" + mode]), 10)
                self.assertEqual(len(r["D1_append_" + mode]), 18)
                self.assertEqual(r["D1_append_" + mode], r["D1"] | r[mode + "8"])
                for key in ("D1_" + mode, "D1_append_" + mode):
                    for stat in ("norm", "zhao"):
                        self.assertEqual(r[key]["d2_" + stat], source["d2"][stat])
                    self.assertEqual(r[key + "+D2"], r[key] | source["delta"])
                    self.assertEqual(len(r[key + "+D2"]), len(r[key]) + 7)

    def test_invalid_records(self):
        first = self.records[0]
        with self.assertRaises(ValueError):
            w.prepare(self.rows, self.records[:-1])
        for patch_row in (
            {"family": "bad"},
            {"variant": "bad"},
            {"series": False},
            {"sha256": "a" * 64},
            {"sha256": self.records[-1]["sha256"]},
            {"extra": 1},
            {"changed": None},
            {"all": {"x": 3}},
            {"changed": first["changed"] | {"target": 1}},
            {"all": first["all"] | {"zero_frac": float("nan")}},
            {"changed": first["changed"] | {"rms_o": True}},
        ):
            with self.subTest(patch_row=patch_row), self.assertRaises(ValueError):
                w.prepare(self.rows, [first | patch_row] + self.records[1:])

    def test_no_leakage(self):
        name, train, test = next(w.base.folds(self.prepared))
        with self.assertRaises(ValueError):
            w.fold(name, train + test[:1], test, self.columns)
        with self.assertRaises(ValueError):
            w.fold(
                name,
                train,
                [test[0] | {"sha256": train[0]["sha256"]}] + test[1:],
                self.columns,
            )
        with patch.object(w, "scaled", wraps=w.scaled) as spy:
            a = w.fold(name, train, test, self.columns)
        self.assertEqual(spy.call_count, 5 * len(self.columns))
        for call in spy.call_args_list[: 4 * len(self.columns)]:
            inner, held, _ = call.args
            self.assertEqual((len(inner), len(held)), (66, 22))
            self.assertFalse({r["family"] for r in inner} & {r["family"] for r in held})
            self.assertEqual(
                {r["sha256"] for r in inner + held}, {r["sha256"] for r in train}
            )
        changed = test[0] | {"variant": "A" if test[0]["variant"] != "A" else "P"}
        for key in self.columns:
            changed[key] = {k: v + 1 for k, v in changed[key].items()}
        b = w.fold(name, train, [changed] + test[1:], self.columns)
        self.assertEqual(a["selected"], b["selected"])
        self.assertEqual(a["nested_choice"], b["nested_choice"])
        self.assertEqual(a["inner_roc_auc"], b["inner_roc_auc"])
        for key in self.columns:
            for method in w.METHODS:
                np.testing.assert_array_equal(
                    a["scores"][key][method][1:], b["scores"][key][method][1:]
                )

    def test_replay_matches_nonlinear(self):
        report = w.evaluate(self.records[::-1])
        json.dumps(report, allow_nan=False)
        baseline = json.loads(w.nl.OUTPUT.read_text())
        self.assertEqual([v["alpha"] for v in w.GRID], [1.0, 10.0, 0.1])
        self.assertEqual(len(report["folds"]), 5)
        self.assertCountEqual(
            [sha for f in report["folds"] for sha in f["test_sha256s"]],
            [r["sha256"] for r in self.rows],
        )
        for block in ("D1", "D1+D2"):
            for method in w.METHODS:
                self.assertEqual(
                    report["macro"][block][method], baseline["macro"][block][method]
                )
                for current, ref in zip(
                    report["folds"], baseline["folds"], strict=True
                ):
                    self.assertEqual(current["test_sha256s"], ref["test_sha256s"])
                    for key in ("scores", "selected"):
                        self.assertEqual(
                            current[key][block][method], ref[key][block][method]
                        )
                    self.assertEqual(
                        current["inner_roc_auc"][block]["linear"],
                        ref["inner_roc_auc"][block]["linear"],
                    )
        for fold in report["folds"]:
            variants = np.array(fold["variants"])
            mask = ~np.isin(variants, ["O", "P"])
            target = np.isin(variants[mask], ["A", "S"])
            self.assertEqual(mask.sum(), 18)
            for key, methods in fold["scores"].items():
                means = np.mean(fold["inner_roc_auc"][key]["linear"], axis=1)
                self.assertAlmostEqual(
                    fold["selected"][key]["linear"]["inner_roc_auc"], max(means)
                )
                for method, scores in methods.items():
                    group = report["by_family"][fold["family"]][key][method]
                    self.assertEqual(group["projections"]["tp"], group["overall"]["tp"])
                    self.assertEqual(
                        group["projections"]["fp"], group["overall"]["fp_R"]
                    )
                    sub = np.array(scores)[mask]
                    self.assertAlmostEqual(
                        group["projections"]["roc_auc"], roc_auc_score(target, sub)
                    )
                    self.assertAlmostEqual(
                        group["projections"]["balanced_accuracy"],
                        balanced_accuracy_score(target, sub >= 0),
                    )

    def test_nested_published_replay(self):
        from sklearn.linear_model import LogisticRegression
        from sklearn.pipeline import make_pipeline
        from sklearn.preprocessing import StandardScaler

        rows, columns = w.prepare(self.rows, w.base.read(w.INPUT))
        report = json.loads(w.OUTPUT.read_text())
        nested = report["nested"]
        self.assertEqual(len(columns), 13)
        self.assertAlmostEqual(
            report["macro"]["D1_append_all+D2"]["linear"]["overall"]["roc_auc"],
            0.9145833333333334,
        )
        self.assertAlmostEqual(nested["macro"]["overall"]["roc_auc"], 0.90625)
        self.assertAlmostEqual(nested["macro"]["projections"]["roc_auc"], 0.875)
        for fold in report["folds"]:
            family = fold["family"]
            train = [r for r in rows if r["family"] != family]
            test = [r for r in rows if r["family"] == family]
            self.assertEqual(fold["test_sha256s"], [r["sha256"] for r in test])

            # Refit independently, without using stored scores or evaluator selection.
            def refit(block, alpha, tr, te):
                def x(data):
                    return [[r[block][k] for k in columns[block]] for r in data]

                model = make_pipeline(
                    StandardScaler(),
                    LogisticRegression(
                        alpha=alpha,
                        class_weight="balanced",
                        max_iter=2000,
                        random_state=0,
                    ),
                )
                model.fit(x(tr), [r["variant"] in ("A", "S") for r in tr])
                return model.decision_function(x(te))

            candidates = {}
            for block in columns:
                for alpha in (1.0, 10.0, 0.1):
                    values = []
                    for inner in sorted(set(w.FAMILIES) - {family}):
                        tr = [r for r in train if r["family"] != inner]
                        val = [r for r in train if r["family"] == inner]
                        y = [r["variant"] in ("A", "S") for r in val]
                        values.append(roc_auc_score(y, refit(block, alpha, tr, val)))
                    candidates[block, alpha] = round(np.mean(values), 12)
            block, alpha = max(candidates, key=candidates.get)
            choice = nested["selected"][family]
            self.assertEqual(
                (choice["block"], choice["params"]["alpha"]), (block, alpha)
            )
            self.assertEqual(choice, fold["nested_choice"])
            score = refit(block, alpha, train, test)
            np.testing.assert_allclose(
                nested["scores"][family], score, rtol=0, atol=1e-12
            )
            self.assertEqual(
                nested["by_family"][family],
                report["by_family"][family][block]["linear"],
            )
