"""Build the detector SVGs with python -m documents.detector_figures."""

from pathlib import Path
from xml.etree import ElementTree as ET

import numpy as np
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler

from detector import bracket_eval
from detector import det_eval as ev

OUTPUT = Path(__file__).resolve().parent / "figures"
DATA = ev.ROOT / "results/detector.jsonl"
RANDOM_EDITS = DATA.with_name("bracket.jsonl")
SEED = 42
REPEATS = 500


def load_rows():
    source, _ = ev.load_features(DATA)
    random_edits = ev.read(RANDOM_EDITS)
    bracket_eval.validate(source, random_edits)
    return [r for r in source if r["variant"] in ("O", "P", "A", "S")] + random_edits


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


def importance(rows, block, repeats=REPEATS):
    rng = np.random.default_rng(SEED)
    baselines, drops = [], []
    for name, train, test in ev.folds(bracket_eval.canonical(rows)):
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


def scatter_canvas():
    root = canvas(568)
    for x, (variant, (name, color, _)) in zip([24, 237, 498, 852, 986], STYLES.items()):
        marker(root, x, 29, variant)
        label(root, x + 17, 36, name, 22, "start", color, True)
    label(
        root,
        560,
        552,
        "Я объединил 60 случайных ортогонализаций в одну группу. Серые линии ведут к исходным координатам.",
        19,
    )
    return root


def number(value, digits):
    return f"{value:.{digits}f}".replace(".", ",").replace("-", "−")


def axes(root, left, right, xlim, ylim, xticks, yticks, xd, yd, xlabel, ylabel):
    def px(x):
        return left + (x - xlim[0]) / (xlim[1] - xlim[0]) * (right - left)

    def py(y):
        return 438 - (y - ylim[0]) / (ylim[1] - ylim[0]) * 340

    for x in xticks:
        line(root, px(x), 98, px(x), 438)
        label(root, px(x), 466, number(x, xd))
    for y in yticks:
        line(root, left, py(y), right, py(y))
        label(root, left - 12, py(y) + 7, number(y, yd), anchor="end")
    line(root, left, 98, left, 438, INK)
    line(root, left, 438, right, 438, INK)
    label(root, (left + right) / 2, 506, xlabel, 23, bold=True)
    label(root, left - 78, 268, ylabel, 22, bold=True, rotate=True)
    return px, py


def scatter(root, rows, coords):
    # Keep isolated points fixed. For dense clusters, choose the nearest
    # available spot on concentric rings and retain an anchor at the true value.
    positions = []
    angles = np.arange(24) * np.pi / 12
    for x, y in coords:
        candidates = [(x, y)] + [
            (x + r * np.cos(a), y + r * np.sin(a))
            for r in range(20, 101, 5)
            for a in angles
        ]
        u, v = next(
            (u, v)
            for u, v in candidates
            if 108 < v < 428
            and 120 < u < 1080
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


def d2_chart(rows):
    root = scatter_canvas()
    label(
        root, 395, 77, "Abliteration и случайная ортогонализация  ·  90", 22, bold=True
    )
    label(root, 925, 77, "Original и Pruning  ·  20", 22, bold=True)
    left = axes(
        root,
        110,
        682,
        (0.048, 0.112),
        (1.23, 2.79),
        [0.05, 0.06, 0.07, 0.08, 0.09, 0.10],
        [1.5, 1.75, 2, 2.25, 2.5, 2.75],
        2,
        2,
        "Zhao residual",
        "Норма правки, %",
    )
    right = axes(
        root,
        790,
        1080,
        (0.9999988, 1.00000035),
        (-0.42, 2.65),
        [0.999999, 1],
        [0, 0.5, 1, 1.5, 2, 2.5],
        6,
        1,
        "Zhao residual",
        "Норма правки, %",
    )
    coords = []
    for row in rows:
        px, py = right if row["variant"] in ("O", "P") else left
        coords.append((px(row["d2"]["zhao"]), py(100 * row["d2"]["norm"])))
    scatter(root, rows, coords)
    return root


def pca_chart(rows):
    root = scatter_canvas()
    xy, ratio = projection(rows)
    titles = [
        f"PC{i}  ·  {number(100 * r, 2)}% дисперсии" for i, r in enumerate(ratio, 1)
    ]
    px, py = axes(
        root,
        110,
        1090,
        (-5, 3.4),
        (-2.55, 2.1),
        range(-5, 4),
        range(-2, 2),
        0,
        0,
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


def importance_chart(rows):
    root = canvas(648)

    def px(value):
        return 575 + 2200 * value

    label(root, 18, 32, "Logistic Regression", 24, "start", bold=True)
    label(root, 660, 32, "Падение test ROC-AUC", 24, bold=True)
    label(root, 1100, 32, "Среднее", 20, "end", bold=True)
    for tick in range(-2, 5):
        x = px(tick * 0.05)
        label(root, x, 68, number(tick * 0.05, 2))
        line(root, x, 80, x, 565, INK if not tick else GRID)
    y = 99
    for block, color in [("d1", TEAL), ("d2", ORANGE)]:
        baseline, drops = importance(rows, block)
        label(
            root,
            18,
            y,
            f"{block.upper()}   ·   baseline {number(baseline.mean(), 3)}",
            22,
            "start",
            color,
            True,
        )
        for key, values in sorted(drops.items(), key=lambda item: -item[1].mean()):
            y += 40
            label(root, 32, y, key, 22, "start")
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
            label(root, 1100, y, number(values.mean(), 5), 21, "end", color, True)
        y += 53
    label(
        root,
        560,
        600,
        "Точка — среднее по пяти семействам. Отрезок — от минимума до максимума.",
        21,
    )
    label(
        root,
        560,
        632,
        f"В каждом LOFO fold я {REPEATS} раз перемешал один признак внутри test family. Seed {SEED}.",
        20,
    )
    return root


def main():
    rows = load_rows()
    OUTPUT.mkdir(exist_ok=True)
    for name, chart in [
        ("d2", d2_chart),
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
