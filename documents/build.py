"""Rebuild the two root PDFs from the repository's Typst sources."""

from pathlib import Path

import typst

from study.analysis import verify

SOURCE = Path(__file__).resolve().parent
ROOT = SOURCE.parent


def main():
    list(verify())
    for name in ("report", "slides"):
        typst.compile(
            str(SOURCE / f"{name}.typ"),
            root=str(ROOT),
            output=str(ROOT / f"{name}.pdf"),
        )


if __name__ == "__main__":
    main()
