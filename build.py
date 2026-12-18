"""Build both PDFs from editable Typst sources."""

from pathlib import Path

import typst

from analysis import verify

if __name__ == "__main__":
    list(verify())
    for name in ("report", "slides"):
        path = Path(__file__).with_name(name)
        typst.compile(
            str(path.with_suffix(".typ")), output=str(path.with_suffix(".pdf"))
        )
