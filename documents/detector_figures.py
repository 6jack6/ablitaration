"""Build the detector SVGs with python -m documents.detector_figures."""

from pathlib import Path
from xml.etree import ElementTree as ET

import numpy as np
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

from detector import delta_eval, normalization
from detector import det_eval as ev

OUTPUT = Path(__file__).resolve().parent / "figures"
BLOCK = "signed_d2_delta"
SEED = 42
REPEATS = 500


def load_rows():
    return normalization.dataset()


def projection(rows):
    """Descriptive only. No labels or projected features enter LOFO."""
    x, _ = ev.feature_matrix(rows, "d1")
    pca = PCA(n_components=2, svd_solver="full")
    xy = pca.fit_transform(StandardScaler().fit_transform(x))
    return xy, pca.explained_variance_ratio_


def auc(y, scores):
    """Vectorized ROC-AUC for batches of 22 scores, with half credit for ties."""
    delta = scores[:, y == 1, None] - scores[:, y == 0][:, None, :]
    return ((delta > 0) + 0.5 * (delta == 0)).mean(axis=(1, 2))


def importance(rows, repeats=REPEATS):
    block = BLOCK
    prepared, _ = delta_eval.prepare(rows, ev.read(delta_eval.INPUT))
    rng = np.random.default_rng(SEED)
    baselines, drops = [], []
    for name, train, test in ev.folds(list(prepared.values())):
        if not name.startswith("lofo:"):
            continue
        ev.assert_disjoint(name, train, test)
        y = np.array([ev.LABEL[r["variant"]] for r in test])
        _, keys = ev.feature_matrix(test, block)
        # Pair permutations across features. Score all batches in one call
        # to the evaluator so the same train-only pipeline handles every batch.
        orders = [rng.permutation(len(test)) for _ in range(repeats)]
        batch = test.copy()
        for key in keys:
            for order in orders:
                for row, j in zip(test, order):
                    values = {**row[block], key: test[j][block][key]}
                    batch.append({**row, block: values})
        scores = ev.lr(train, batch, block).reshape(-1, len(test))
        areas = auc(y, scores)
        baselines.append(areas[0])
        drops.append(areas[0] - areas[1:].reshape(len(keys), repeats).mean(axis=1))
    return np.array(baselines), dict(zip(keys, np.array(drops).T))


INK = "#132e46"
TEAL = "#006f69"
ORANGE = "#b43b13"
GRID = "#dce5ec"
FAMILIES = ("Llama", "Qwen", "Mistral", "OLMo", "Granite")
STYLES = {
    "A": ("Full abliteration", ORANGE, "circle"),
    "S": ("Selective abliteration", "#862452", "triangle"),
    "R": ("Случайная ортогонализация", TEAL, "circle"),
    "P": ("Pruning", "#694394", "diamond"),
    "O": ("Original", INK, "square"),
}


def display_group(row):
    variant = row["variant"]
    return "R" if variant.startswith("R") else variant


def canvas(height):
    root = ET.Element(
        "svg",
        xmlns="http://www.w3.org/2000/svg",
        width="1120",
        height=str(height),
        viewBox=f"0 0 1120 {height}",
    )
    ET.SubElement(root, "rect", width="1120", height=str(height), fill="white")
    return root


def label(
    root, x, y, value, size=20, anchor="middle", color=INK, bold=False, rotate=False
):
    node = ET.SubElement(
        root,
        "text",
        x=str(x),
        y=str(y),
        fill=color,
        **{
            "font-family": "Arial, sans-serif",
            "font-size": str(size),
            "text-anchor": anchor,
            "font-weight": "bold" if bold else "normal",
        },
    )
    if rotate:
        node.set("transform", f"rotate(-90 {x} {y})")
    node.text = str(value)


def line(root, x, y, u, v, color=GRID, width=1.4):
    ET.SubElement(
        root,
        "line",
        x1=f"{x:.2f}",
        y1=f"{y:.2f}",
        x2=f"{u:.2f}",
        y2=f"{v:.2f}",
        stroke=color,
        **{"stroke-width": str(width)},
    )


def marker(root, x, y, variant):
    _, color, shape = STYLES[variant]
    node = ET.SubElement(
        root,
        "g",
        transform=f"translate({x:.2f} {y:.2f})",
        stroke=color,
        fill=color if variant in ("A", "S") else "white",
        **{"stroke-width": "2.5", "stroke-linejoin": "round"},
    )
    if shape == "circle":
        ET.SubElement(node, "circle", r="6")
    else:
        points = {
            "triangle": "0,-7 -7,5 7,5",
            "diamond": "0,-8 -7,0 0,8 7,0",
            "square": "-6,-6 6,-6 6,6 -6,6",
        }
        ET.SubElement(node, "polygon", points=points[shape])
    return node


def scatter_canvas(height):
    root = canvas(height)
    for x, (variant, (name, color, _)) in zip([24, 237, 498, 852, 986], STYLES.items()):
        marker(root, x, 29, variant)
        label(root, x + 17, 36, name, 22, "start", color, True)
    return root


def number(value, digits):
    return f"{value:.{digits}f}".replace(".", ",").replace("-", "−")


def axes(root, left, right, xlim, ylim, xticks, yticks, xlabel, ylabel, plane=None):
    def px(x):
        return left + (x - xlim[0]) / (xlim[1] - xlim[0]) * (right - left)

    def py(y):
        return 438 - (y - ylim[0]) / (ylim[1] - ylim[0]) * 340

    if plane is not None:
        w, bias = plane
        y1, y2 = [py(-(w[0] * x + bias) / w[1]) for x in xlim]
        regions(root, left, right, y1, y2, w[1] < 0)
    for x in xticks:
        line(root, px(x), 98, px(x), 438)
        label(root, px(x), 466, number(x, 0))
    for y in yticks:
        line(root, left, py(y), right, py(y))
        label(root, left - 12, py(y) + 7, number(y, 0), anchor="end")
    line(root, left, 98, left, 438, INK)
    line(root, left, 438, right, 438, INK)
    label(root, (left + right) / 2, 506, xlabel, 23, bold=True)
    label(root, left - 78, 268, ylabel, 22, bold=True, rotate=True)
    if plane is not None:
        line(root, left, y1, right, y2, INK, 3)

    def boundary(u):
        return y1 + (u - left) * (y2 - y1) / (right - left)

    return px, py, boundary if plane is not None else None


def scatter(root, rows, coords, left=110, right=1090, boundary=None):
    # Keep isolated points fixed. For dense clusters, choose the nearest
    # available spot on concentric rings and retain an anchor at the true value.
    positions = []
    angles = np.arange(24) * np.pi / 12
    for x, y in coords:
        candidates = [(x, y)] + [
            (x + r * np.cos(a), y + r * np.sin(a))
            for r in range(20, 161, 5)
            for a in angles
        ]
        u, v = next(
            (u, v)
            for u, v in candidates
            if 108 < v < 428
            and left + 10 < u < right - 10
            and (
                boundary is None
                or (
                    abs(v - boundary(u)) > 10
                    and (v - boundary(u)) * (y - boundary(x)) >= 0
                )
            )
            and all((u - i) ** 2 + (v - j) ** 2 >= 18**2 for i, j in positions)
            and all(
                (u - i) ** 2 + (v - j) ** 2 >= 11**2
                for i, j in coords
                if (i, j) != (x, y)
            )
        )
        positions.append((u, v))
        if (u, v) != (x, y):
            line(root, x, y, u, v, "#8295a4", 1.3)
    for (x, y), (u, v) in zip(coords, positions):
        if (u, v) != (x, y):
            ET.SubElement(
                root, "circle", cx=f"{x:.2f}", cy=f"{y:.2f}", r="2.7", fill="#526778"
            )
    for row, (x, y), (u, v) in zip(rows, coords, positions):
        group = display_group(row)
        node = marker(root, u, v, group)
        node.set("data-group", group)
        node.set("id", f"point-{row['sha256'][:16]}")
        node.set("data-anchor", f"{x:.2f} {y:.2f}")


def families_chart(rows):
    root = scatter_canvas(568)
    label(
        root,
        560,
        552,
        "Я увидел пять кластеров по семействам и решил вычесть признаки Original каждого семейства.",
        19,
    )
    xy, ratio = projection(rows)
    titles = [
        f"PC{i}  ·  {number(100 * r, 2)}% дисперсии" for i, r in enumerate(ratio, 1)
    ]
    px, py, _ = axes(
        root,
        110,
        1090,
        (-5, 3.4),
        (-2.55, 2.1),
        range(-5, 4),
        range(-2, 2),
        *titles,
    )
    scatter(root, rows, [(px(x), py(y)) for x, y in xy])
    for family, name in zip(ev.FAMILIES, FAMILIES):
        center = xy[[row["family"] == family for row in rows]].mean(axis=0)
        label(
            root,
            px(center[0]),
            py(center[1]) + (104 if family == "granite" else -74),
            name,
            22,
            bold=True,
        )
    return root


def section(train, test):
    """Restrict the fitted 17D decision score to the first two train PCs."""
    ev.assert_disjoint("lofo:llama", train, test)
    x, keys = ev.feature_matrix(train, BLOCK)
    z, other = ev.feature_matrix(test, BLOCK)
    if keys != other:
        raise ValueError("train/test feature mismatch")
    scaler = StandardScaler().fit(x)
    x, z = scaler.transform(x), scaler.transform(z)
    y = [ev.LABEL[r["variant"]] for r in train]
    model = LogisticRegression(
        alpha=1.0,
        class_weight="balanced",
        solver="lbfgs",
        random_state=0,
        max_iter=2000,
    ).fit(x, y)
    pca = PCA(n_components=2, svd_solver="full").fit(x)
    # Inverse PCA with omitted components zero maps (u,v) to the train
    # center plus the two loadings. The classifier itself stays in 17D.
    weights = pca.components_ @ model.coef_[0]
    intercept = model.decision_function(pca.mean_[None, :])[0]
    return (
        pca.transform(x),
        pca.transform(z),
        pca.explained_variance_ratio_,
        weights,
        intercept,
        model.decision_function(z),
    )


def pca_chart(rows):
    prepared, _ = delta_eval.prepare(rows, ev.read(delta_eval.INPUT))
    train = [r for r in prepared.values() if r["family"] != "llama"]
    test = [r for r in prepared.values() if r["family"] == "llama"]
    a, b, ratio, w, bias, scores = section(train, test)
    root = scatter_canvas(650)
    titles = [f"PC{i}  ·  {number(100 * r, 2)}%" for i, r in enumerate(ratio, 1)]
    panels = [
        (
            train,
            a,
            100,
            538,
            (-8, 8),
            (-10, 7),
            range(-8, 9, 4),
            range(-9, 7, 3),
            "Train  ·  4 семейства  ·  88",
        ),
        (
            test,
            b,
            665,
            1090,
            (-10, 7),
            (-6, 6),
            range(-9, 7, 3),
            range(-6, 7, 3),
            "Test  ·  Llama  ·  22",
        ),
    ]
    for subset, xy, left, right, xlim, ylim, xt, yt, title in panels:
        label(root, (left + right) / 2, 78, title, 23, bold=True)
        px, py, boundary = axes(
            root, left, right, xlim, ylim, xt, yt, *titles, plane=(w, bias)
        )
        scatter(root, subset, [(px(x), py(y)) for x, y in xy], left, right, boundary)
    for x, fill, title in [
        (60, POSITIVE, "Abliteration"),
        (310, NEGATIVE, "Без abliteration"),
    ]:
        ET.SubElement(
            root,
            "rect",
            x=str(x),
            y="530",
            width="34",
            height="22",
            fill=fill,
            stroke=INK,
        )
        label(root, x + 45, 549, title, 22, "start")
    line(root, 620, 541, 678, 541, INK, 3)
    label(root, 695, 549, "Граница LR в сечении PC1–PC2", 22, "start", bold=True)
    different = np.count_nonzero((b @ w + bias >= 0) != (scores >= 0))
    label(
        root,
        560,
        590,
        "Для сечения D1 + D2 я обнулил PC3–PC17. Серые линии ведут к проекциям точек.",
        21,
    )
    label(
        root,
        560,
        627,
        f"У {different} из {len(test)} примеров Llama класс в сечении отличается от решения LR по 17 признакам.",
        21,
        bold=True,
    )
    return root


POSITIVE = "#ffe3cc"
NEGATIVE = "#d6f1ed"


def regions(root, left, right, y1, y2, positive_below):
    if not (98 < min(y1, y2) and max(y1, y2) < 438):
        raise ValueError("Review plot limits: section must meet both vertical edges")
    for edge, fill in [(98, NEGATIVE), (438, POSITIVE)]:
        if not positive_below:
            fill = NEGATIVE if fill == POSITIVE else POSITIVE
        ET.SubElement(
            root,
            "polygon",
            fill=fill,
            points=f"{left},{edge} {right},{edge} {right},{y2:.2f} {left},{y1:.2f}",
        )


# Public groups differ from the historical prefixes in the evaluator.
FEATURES = {
    "d1_neighbor_alignment": ("D1", "Δ Neighbor alignment"),
    "d1_rms_down": ("D1", "Δ RMS down"),
    "d1_rms_embed": ("D1", "Δ RMS embeddings"),
    "d1_rms_o": ("D1", "Δ RMS output"),
    "d1_spectral_concentration": ("D1", "Δ Spectral concentration"),
    "d1_spectral_entropy_norm": ("D1", "Δ Spectral entropy (norm.)"),
    "d1_stable_rank_norm": ("D1", "Δ Stable rank (norm.)"),
    "d1_zero_frac": ("D1", "Δ Доля нулей"),
    "d2_zhao": ("D1", "Zhao residual"),
    "d2_norm": ("D1", "Норма правки"),
    "e1": ("D2", "E1 в средней части сети"),
    "energy_0": ("D2", "Доля энергии в первой трети"),
    "energy_1": ("D2", "Доля энергии в средней трети"),
    "energy_2": ("D2", "Доля энергии в последней трети"),
    "pair": ("D2", "Cosine внутри слоя (модуль)"),
    "prev": ("D2", "Cosine соседних слоёв (модуль)"),
    "h": ("D2", "Spectral entropy правки"),
}


def importance_chart(rows):
    baseline, drops = importance(rows)
    root = canvas(784)

    def px(value):
        return 486 + 1990 * value

    label(root, 18, 32, "Logistic Regression  ·  D1 + D2", 22, "start", bold=True)
    label(root, 710, 32, "Падение test ROC-AUC", 24, bold=True)
    label(root, 1100, 32, "Среднее", 20, "end", bold=True)
    label(
        root, 18, 72, f"Baseline ROC-AUC  ·  {number(baseline.mean(), 5)}", 21, "start"
    )
    for tick in range(6):
        x = px(tick * 0.05)
        label(root, x, 72, number(tick * 0.05, 2))
        line(root, x, 86, x, 669, INK if not tick else GRID)
    for i, (key, values) in enumerate(
        sorted(drops.items(), key=lambda item: -item[1].mean())
    ):
        y = 113 + 34 * i
        prefix, name = FEATURES[key]
        color = TEAL if prefix == "D1" else ORANGE
        label(root, 18, y, prefix, 20, "start", color, True)
        label(root, 65, y, name, 20, "start")
        lo, hi = px(values.min()), px(values.max())
        line(root, lo, y - 7, hi, y - 7, color, 3)
        for x in (lo, hi):
            line(root, x, y - 14, x, y, color, 2)
        ET.SubElement(
            root,
            "circle",
            cx=f"{px(values.mean()):.2f}",
            cy=str(y - 7),
            r="8",
            fill=color,
            stroke="white",
            **{"stroke-width": "1.5"},
        )
        label(root, 1100, y, number(values.mean(), 4), 21, "end", color, True)
    label(
        root,
        560,
        703,
        "Знаком Δ я отметил разность с Original того же семейства.",
        20,
    )
    label(
        root,
        560,
        736,
        f"Я перемешивал каждый признак внутри test family по {REPEATS} раз. Seed {SEED}.",
        20,
    )
    label(
        root,
        560,
        769,
        "Точка — среднее по пяти семействам. Отрезок — от минимума до максимума.",
        20,
    )
    return root


def main():
    rows = load_rows()
    OUTPUT.mkdir(exist_ok=True)
    for name, chart in [
        ("families", families_chart),
        ("pca", pca_chart),
        ("importance", importance_chart),
    ]:
        root = chart(rows)
        ET.indent(root)
        ET.ElementTree(root).write(
            OUTPUT / f"{name}.svg", encoding="utf-8", xml_declaration=True
        )


if __name__ == "__main__":
    main()
