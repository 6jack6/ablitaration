"""Draw the depth weights used by detector.depth. Run python -m documents.legendre."""

from xml.etree import ElementTree as ET

import numpy as np

from detector.depth import legendre_basis
from documents.detector_figures import GRID, INK, ORANGE, OUTPUT, TEAL, label, line

SVG = OUTPUT / "legendre.svg"
SERIES = (
    (
        INK,
        "none",
        "P0",
        "Одинаковый вес",
        "Для изменённых весов момент",
        "энергии равен 1.",
    ),
    (TEAL, "15 9", "P1", "Начало и конец", "Вес растёт от −1 до +1."),
    (
        ORANGE,
        "none",
        "P2",
        "Края и середина",
        "На краях +1, в середине −0,5.",
    ),
)


def chart():
    root = ET.Element(
        "svg",
        xmlns="http://www.w3.org/2000/svg",
        width="1200",
        height="420",
        viewBox="0 0 1200 420",
    )
    ET.SubElement(root, "rect", width="1200", height="420", fill="white")
    label(root, 28, 202, "Вес слоя", 24, bold=True, rotate=True)
    for x, text in [(108, "Начало"), (410, "Середина"), (712, "Конец")]:
        line(root, x, 45, x, 349)
        label(root, x, 390, text, 24, bold=True)
    for value, tick in [(1, "+1"), (0.5, "+0,5"), (0, "0"), (-0.5, "−0,5"), (-1, "−1")]:
        y = 197 - 152 * value
        line(root, 108, y, 712, y, GRID if value else "#758B9E", 1.5 if value else 2)
        label(root, 94, y + 8, tick, 22, "end")
    # The smooth curves show the basis. Actual features sample layer midpoints.
    u = np.linspace(-1, 1, 241)
    for i, (weights, (color, dashes, code, title, *notes)) in enumerate(
        zip(legendre_basis(u, 2).T, SERIES, strict=True)
    ):
        points = " ".join(
            f"{410 + 302 * t:.2f},{197 - 152 * w:.2f}"
            for t, w in zip(u, weights, strict=True)
        )
        style = {
            "fill": "none",
            "stroke": color,
            "stroke-width": "5",
            "stroke-linejoin": "round",
            "stroke-dasharray": dashes,
        }
        ET.SubElement(root, "polyline", id=code, points=points, **style)
        y = 53 + i * 128
        ET.SubElement(root, "line", x1="758", x2="819", y1=str(y), y2=str(y), **style)
        label(root, 834, y + 9, f"{code}   {title}", 25, "start", color, True)
        for j, note in enumerate(notes):
            label(root, 758, y + 49 + 31 * j, note, 22, "start")
    return root


def main():
    root = chart()
    ET.indent(root)
    SVG.parent.mkdir(exist_ok=True)
    ET.ElementTree(root).write(SVG, encoding="utf-8", xml_declaration=True)


if __name__ == "__main__":
    main()
