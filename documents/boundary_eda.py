"""CPU-only LOFO diagnostics for the D1 + D2 boundary. Run python -m documents.boundary_eda."""

import json
from xml.etree import ElementTree as ET

import numpy as np
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score, roc_auc_score
from sklearn.preprocessing import StandardScaler

from detector import delta_eval
from detector import det_eval as ev
from documents import detector_figures as fig

OUTPUT = ev.ROOT / "results/boundary_eda.json"
SVG = fig.OUTPUT / "boundary_eda.svg"


def metrics(y, scores):
    pred = scores >= 0
    return {
        "roc_auc": float(roc_auc_score(y, scores)),
        "balanced_accuracy": float(balanced_accuracy_score(y, pred)),
        "tp": int(sum(pred & y)),
        "fp": int(sum(pred & ~y)),
    }


def ranked(keys, values):
    return {keys[i]: float(values[i]) for i in np.argsort(-np.abs(values))}


def sensitivity(x, z, keys, labels, y, test, model, full):
    """Two post-hoc checks using the same train-only standardization."""
    from sklearn.base import clone

    keep = np.array(keys) != "d1_rms_embed"
    if keep.sum() != 16:
        raise ValueError("expected a single embedding RMS feature")
    variants = np.array([r["variant"] for r in test])
    projected = ~np.isin(variants, ["O", "P"])
    scores = {"original": full}
    for key, a, b in (
        ("clip3", np.clip(x, -3, 3), np.clip(z, -3, 3)),
        ("without_rms_embed", x[:, keep], z[:, keep]),
    ):
        scores[key] = clone(model).fit(a, labels.astype(int)).decision_function(b)
    return {
        key: {
            "overall": metrics(y, s),
            "projections": metrics(y[projected], s[projected]),
        }
        for key, s in scores.items()
    }


def analyze(name, train, test):
    ev.assert_disjoint(name, train, test)
    x, keys = ev.feature_matrix(train, fig.BLOCK)
    z, other = ev.feature_matrix(test, fig.BLOCK)
    if keys != other or len(keys) != 17:
        raise ValueError("unexpected feature columns")
    labels = np.array([ev.LABEL[r["variant"]] for r in train], dtype=bool)
    y = np.array([ev.LABEL[r["variant"]] for r in test], dtype=bool)
    scaler = StandardScaler().fit(x)
    x, z = scaler.transform(x), scaler.transform(z)
    model = LogisticRegression(
        alpha=1.0,
        class_weight="balanced",
        solver="lbfgs",
        random_state=0,
        max_iter=2000,
    ).fit(x, labels.astype(int))
    pca = PCA(svd_solver="full").fit(x)
    train_score = model.decision_function(x)
    full = model.decision_function(z)
    np.testing.assert_allclose(full, ev.lr(train, test, fig.BLOCK), atol=1e-10)
    w = model.coef_[0]
    pc_w = pca.components_ @ w
    fractions = np.cumsum(pc_w**2) / np.dot(w, w)
    scores = model.decision_function(pca.mean_[None, :])[0] + np.cumsum(
        pca.transform(z) * pc_w, axis=1
    )
    np.testing.assert_allclose(scores[:, -1], full, atol=1e-10)
    section = scores[:, 1]
    curve = []
    for k, s in enumerate(scores.T, 1):
        curve.append(
            dict(
                k=k,
                train_variance=float(pca.explained_variance_ratio_[:k].sum()),
                direction_squared=float(fractions[k - 1]),
                changes=int(sum((s >= 0) != (full >= 0))),
                **metrics(y, s),
            )
        )
    checks = sensitivity(x, z, keys, labels, y, test, model, full)
    classes = {}
    for label, group in [(True, "abliteration"), (False, "other")]:
        a, b = labels == label, y == label
        diff = z[b].mean(0) - x[a].mean(0)
        classes[group] = {
            "train_mean": float(train_score[a].mean()),
            "test_mean": float(full[b].mean()),
            "section_mean": float(section[b].mean()),
            "test_median": float(np.median(full[b])),
            "train_median": float(np.median(train_score[a])),
            "mean_shift": float(full[b].mean() - train_score[a].mean()),
            "feature_shift_sd": ranked(keys, diff),
            "score_contributions": ranked(keys, w * diff),
        }
    points = []
    for i, r in enumerate(test):
        j = int(np.abs(z[i]).argmax())
        points.append(
            {
                "id": r["sha256"][:16],
                "group": fig.display_group(r),
                "series": r["series"],
                "positive": bool(y[i]),
                "full": float(full[i]),
                "section": float(section[i]),
                "largest_feature": keys[j],
                "z": float(z[i, j]),
                "extreme_features": ranked(
                    [k for k, v in zip(keys, z[i]) if abs(v) > 3],
                    z[i][np.abs(z[i]) > 3],
                ),
            }
        )
    return {
        "sensitivity": checks,
        "train_n": len(train),
        "test_n": len(test),
        "full": metrics(y, full),
        "section": curve[1],
        "pc_variance": pca.explained_variance_ratio_.tolist(),
        "curve": curve,
        "first_exact_k": next(r["k"] for r in curve if not r["changes"]),
        "stable_exact_k": 1 + max((r["k"] for r in curve if r["changes"]), default=0),
        "direction95_k": next(r["k"] for r in curve if r["direction_squared"] >= 0.95),
        "classes": classes,
        "points": points,
    }


def evaluate():
    prepared, _ = delta_eval.prepare(fig.load_rows(), ev.read(delta_eval.INPUT))
    families = {
        name.split(":")[1]: analyze(name, train, test)
        for name, train, test in ev.folds(list(prepared.values()))
        if name.startswith("lofo:")
    }
    macro = {
        mode: {
            key: float(np.mean([f[mode][key] for f in families.values()]))
            for key in ("roc_auc", "balanced_accuracy")
        }
        for mode in ("section", "full")
    }
    sensitivity_macro = {}
    for method in ("original", "clip3", "without_rms_embed"):
        sensitivity_macro[method] = {}
        for group in ("overall", "projections"):
            entries = [f["sensitivity"][method][group] for f in families.values()]
            sensitivity_macro[method][group] = {
                key: (sum if key in ("tp", "fp") else average)(
                    [e[key] for e in entries]
                )
                for key in entries[0]
            }
    return {
        "block": fig.BLOCK,
        "threshold": 0,
        "macro": macro,
        "families": families,
        "sensitivity": sensitivity_macro,
        "displaced_markers": marker_counts(prepared),
        "notes": {
            "direction_squared": "Fraction of squared standardized LR coefficient norm in leading train PCs.",
            "stable_exact_k": "Smallest k from which all larger sections also agree with full LR decisions on this test fold.",
            "shift": "Test minus train class means. Contributions use the standardized coefficients of the original 17D model.",
            "extreme_features": "Absolute train-standardized value above 3, for description only.",
            "sensitivity": "Post hoc only. Refit LR after clipping train and test to +/-3 or removing embedding RMS difference. Macro means across folds, TP and FP summed.",
        },
    }


def average(values):
    return float(np.mean(values))


def marker_counts(prepared):
    points = ET.parse(fig.OUTPUT / "pca.svg").findall(".//{*}g[@id]")
    split = {
        "point-" + sha[:16]: ("test" if r["family"] == "llama" else "train")
        for sha, r in prepared.items()
    }
    if len(points) != len(split) or {p.get("id") for p in points} != set(split):
        raise ValueError("unexpected slide marker IDs")
    result = {"train": 0, "test": 0}
    for p in points:
        if p.get("transform") != "translate(" + p.get("data-anchor") + ")":
            result[split[p.get("id")]] += 1
    return result


def score_marker(root, x, y, color, filled):
    ET.SubElement(
        root,
        "circle",
        cx=f"{x:.3f}",
        cy=str(y),
        r="5.1" if filled else "4.5",
        stroke=color,
        fill=color if filled else "white",
        **{"stroke-width": "2"},
    )


def chart(report):
    root = fig.canvas(755)
    label, line = fig.label, fig.line
    label(
        root,
        560,
        34,
        "Как меняется decision score при переходе от 17 признаков к двум PC",
        27,
        bold=True,
    )
    for x, text, color, filled in [
        (26, "LR по 17 признакам", fig.INK, True),
        (266, "Сечение PC1–PC2", fig.INK, False),
        (506, "Abliteration", fig.ORANGE, True),
        (682, "Без abliteration", fig.TEAL, True),
    ]:
        score_marker(root, x, 69, color, filled)
        label(root, x + 15, 76, text, 20, "start", color)
    line(root, 891, 56, 891, 80, fig.INK, 2)
    label(root, 905, 76, "Порог 0", 20, "start")
    for i, (family, title) in enumerate(zip(ev.FAMILIES, fig.FAMILIES)):
        fold = report["families"][family]
        left = 19 + 220 * i

        def px(value, left=left):
            # Same asinh axis for every fold, with more space near the threshold.
            return left + 187 * (np.arcsinh(value * 2) + np.arcsinh(36)) / (
                np.arcsinh(8) + np.arcsinh(36)
            )

        label(root, left + 94, 119, title, 23, bold=True)
        for tick in (-16, -4, -1, 0, 1, 4):
            label(root, px(tick), 147, str(tick).replace("-", "−"), 16, bold=tick == 0)
            line(
                root,
                px(tick),
                157,
                px(tick),
                588,
                fig.GRID if tick else fig.INK,
                1.4 if tick else 2,
            )
        line(root, left - 4, 277, left + 194, 277, "#a4b5c5")
        points = sorted(fold["points"], key=lambda p: (not p["positive"], -p["full"]))
        for j, p in enumerate(points):
            y = 170 + 19 * j + (12 if j >= 6 else 0)
            color = fig.ORANGE if p["positive"] else fig.TEAL
            a, b = px(p["full"]), px(p["section"])
            group = ET.SubElement(root, "g", id="point-" + p["id"])
            line(group, a, y, b, y, color, 2)
            score_marker(group, b, y, color, False)
            score_marker(group, a, y, color, True)
        label(
            root, left + 94, 617, f"{fold['section']['changes']} из 22", 22, bold=True
        )
    label(
        root,
        560,
        649,
        "Под каждой панелью я указал число примеров, сменивших класс при пороге 0.",
        20,
    )
    label(
        root,
        560,
        683,
        "Каждая строка — один test checkpoint. Цвет показывает истинный класс. Шкала asinh растянута у нуля.",
        19,
    )
    olmo = report["families"]["olmo"]["points"]
    full = sum(p["full"] >= 0 for p in olmo)
    section = sum(p["section"] >= 0 for p in olmo)
    label(
        root,
        560,
        729,
        f"На OLMo я получил {full} положительных решений из {len(olmo)} у полной LR и {section} в сечении.",
        22,
        bold=True,
    )
    return root


def main():
    report = evaluate()
    root = chart(report)
    ET.indent(root)
    ET.ElementTree(root).write(SVG, encoding="utf-8", xml_declaration=True)
    OUTPUT.write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    print(OUTPUT, SVG, sep="\n")


if __name__ == "__main__":
    main()
