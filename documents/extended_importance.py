"""Top eight permutation drops for the fixed extended feature set."""

import json
from pathlib import Path
from xml.etree import ElementTree as ET

import numpy as np
from sklearn.linear_model import LogisticRegression

from detector import weight_delta_eval as w
from documents import detector_figures as fig

OUTPUT = Path(__file__).with_name("figures") / "extended_importance.svg"
BLOCK = "D1_append_all+D2"
REPEATS = 500
SEED = 42


def fold_drops(train, test, record, columns, rng, repeats):
    family = record["family"]
    w.base.assert_disjoint("lofo:" + family, train, test)
    if record["test_sha256s"] != [r["sha256"] for r in test]:
        raise ValueError("held-out checkpoint mismatch")
    if sorted(train[0][BLOCK]) != columns or len(columns) != 25:
        raise ValueError("expected the recorded 25 columns")
    params = record["selected"][BLOCK]["linear"]["params"]
    x, z = w.scaled(train, test, BLOCK)
    model = LogisticRegression(
        **params, class_weight="balanced", max_iter=2000, solver="lbfgs", random_state=0
    )
    model.fit(x, w.nl.labels(train))
    y = w.nl.labels(test)
    scores = model.decision_function(z)
    np.testing.assert_allclose(
        scores, record["scores"][BLOCK]["linear"], atol=1e-12, rtol=0
    )
    baseline = w.nl.auc(y, scores)

    # Use the same 500 permutations across columns within this test family.
    orders = np.stack([rng.permutation(len(test)) for _ in range(repeats)])
    batch = np.tile(z, (repeats, 1))
    drops = []
    for j in range(len(columns)):
        batch[:, j] = z[orders, j].ravel()
        permuted = model.decision_function(batch).reshape(repeats, len(test))
        drops.append(baseline - fig.auc(y, permuted).mean())
        batch[:, j] = np.tile(z[:, j], repeats)
    return baseline, drops


def importance(report, rows, repeats=REPEATS):
    records = {f["family"]: f for f in report["folds"]}
    columns = report["columns"][BLOCK]
    rng = np.random.default_rng(SEED)
    areas, drops = [], []
    for name, train, test in w.base.folds(rows):
        if name.startswith("lofo:"):
            record = records[name.split(":")[1]]
            area, values = fold_drops(train, test, record, columns, rng, repeats)
            areas.append(area)
            drops.append(values)
    expected = report["macro"][BLOCK]["linear"]["overall"]["roc_auc"]
    np.testing.assert_allclose(np.mean(areas), expected, atol=1e-12, rtol=0)
    return float(np.mean(areas)), dict(zip(columns, np.asarray(drops).T, strict=True))


def top_eight(drops):
    return sorted(drops.items(), key=lambda item: (-item[1].mean(), item[0]))[:8]


def feature_name(key):
    if key.startswith("weight_delta_"):
        _, name = fig.FEATURES[key.replace("weight_delta_", "d1_")]
        return "ΔW", name.removeprefix("Δ ")
    return fig.FEATURES[key]


def chart(baseline, drops):
    root = fig.canvas(600)
    colors = {"D1": fig.TEAL, "D2": fig.ORANGE, "ΔW": "#62449b"}
    top = top_eight(drops)
    low = min(-1, int(np.floor(min(v.min() for _, v in top) / 0.05)))
    high = max(1, int(np.ceil(max(v.max() for _, v in top) / 0.05)))

    def px(value):
        return 474 + (value / 0.05 - low) * 513 / (high - low)

    fig.label(root, 18, 35, "Топ-8 из 25 признаков", 26, "start", bold=True)
    fig.label(root, 730, 35, "Падение ROC-AUC", 25, bold=True)
    fig.label(root, 1100, 35, "Среднее", 22, "end", bold=True)
    fig.label(
        root, 18, 73, "Исходный ROC-AUC  ·  " + fig.number(baseline, 5), 21, "start"
    )
    for i, (key, values) in enumerate(top):
        if i % 2 == 0:
            ET.SubElement(
                root,
                "rect",
                x="6",
                y=str(89 + 50 * i),
                width="1108",
                height="50",
                fill="#f3f7fa",
            )
    for tick in range(low, high + 1):
        x = px(tick * 0.05)
        fig.label(root, x, 73, fig.number(tick * 0.05, 2), 18)
        fig.line(
            root,
            x,
            89,
            x,
            489,
            fig.INK if not tick else fig.GRID,
            2 if not tick else 1.3,
        )
    for i, (key, values) in enumerate(top):
        source, name = feature_name(key)
        color = colors[source]
        y = 114 + 50 * i
        fig.label(root, 18, y + 7, source, 21, "start", color, True)
        fig.label(root, 74, y + 7, name, 21, "start")
        a, b = px(values.min()), px(values.max())
        fig.line(root, a, y, b, y, color, 3.5)
        for x in (a, b):
            fig.line(root, x, y - 8, x, y + 8, color, 2.5)
        ET.SubElement(
            root,
            "circle",
            cx=f"{px(values.mean()):.2f}",
            cy=str(y),
            r="9",
            fill=color,
            stroke="white",
            **{"stroke-width": "2"},
        )
        fig.label(
            root, 1100, y + 7, fig.number(values.mean(), 4), 22, "end", color, True
        )
    fig.label(
        root,
        560,
        522,
        "Точка — среднее по пяти семействам. Отрезок — от минимума до максимума по семействам.",
        20,
    )
    fig.label(
        root,
        560,
        553,
        "ΔW — признаки разности весов. Δ в D1 — разность значений признака.",
        20,
    )
    fig.label(
        root,
        560,
        584,
        f"Я перемешивал каждый признак внутри тестового семейства {REPEATS} раз. Seed {SEED}.",
        20,
    )
    return root


def build():
    report = json.loads(w.OUTPUT.read_text(encoding="utf-8"))
    rows, _ = w.prepare(w.nl.dataset(), w.base.read(w.INPUT))
    root = chart(*importance(report, rows))
    ET.indent(root)
    return ET.tostring(root, encoding="utf-8", xml_declaration=True)


if __name__ == "__main__":
    OUTPUT.write_bytes(build())
    print(OUTPUT)
