#!/usr/bin/env python3
"""Replace the two Colab-fragile HTML Markdown cells in seminar14_mamba.ipynb.

Run from any directory:
    python notebooks/14_mamba/apply_colab_svg_patch.py

The SVG assets are committed alongside this script. Pin both images to the
reviewed artwork revision so the notebook can be previewed before merge.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

NOTEBOOK = Path(__file__).with_name("seminar14_mamba.ipynb")
ARTWORK_REVISION = "4623e78d9c111443a93e3e3dfb409d95f8bb8362"
RAW = (
    "https://raw.githubusercontent.com/SergeyMalashenko/2026_ML3/"
    f"{ARTWORK_REVISION}/notebooks/14_mamba/assets/"
)

TITLE_MARKDOWN = [
    "# Семинар 14. HiPPO, модели в пространстве состояний и Mamba\n",
    "\n",
    "**ML3 · Семинар 14 · 9 декабря 2026**\n",
    "\n",
    "Разберём, зачем нужна другая организация памяти в моделях последовательностей "
    "и как перейти от явного хранения истории к состоянию фиксированной размерности. "
    "Свяжем ортогональную проекцию с динамическими системами, сравним модели в задаче "
    "копирования с задержкой и рассмотрим применение селективных SSM в MambaVision.\n",
    "\n",
    f"![Mamba — модель в пространстве состояний]({RAW}mamba-banner.svg)\n",
]

MAP_MARKDOWN = [
    "[![Зачем нужна другая организация памяти? От зависимости от истории "
    "к полному вниманию, состоянию фиксированной размерности и проекции HiPPO.]"
    f"({RAW}hippo-memory-map.svg)]({RAW}hippo-memory-map.svg)\n"
]


def source_text(cell: dict) -> str:
    source = cell.get("source", "")
    return "".join(source) if isinstance(source, list) else source


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=NOTEBOOK,
                        help="Destination notebook (default: update the source in place)")
    output = parser.parse_args().output
    data = json.loads(NOTEBOOK.read_text(encoding="utf-8"))
    title_hits = []
    map_hits = []

    for index, cell in enumerate(data.get("cells", [])):
        if cell.get("cell_type") != "markdown":
            continue
        source = source_text(cell)
        if source.startswith("# Семинар 14.") and "<table" in source and "<img" in source:
            title_hits.append(index)
        if '<div class="hippo-map">' in source:
            map_hits.append(index)

    if len(title_hits) != 1 or len(map_hits) != 1:
        raise RuntimeError(
            "Expected exactly one title HTML cell and one hippo-map cell; "
            f"found title={title_hits}, map={map_hits}. No changes written."
        )

    data["cells"][title_hits[0]]["source"] = TITLE_MARKDOWN
    data["cells"][map_hits[0]]["source"] = MAP_MARKDOWN
    output.write_text(
        json.dumps(data, ensure_ascii=False, indent=1) + "\n",
        encoding="utf-8",
    )
    print(
        f"Updated {output.name}: title cell {title_hits[0]}, "
        f"diagram cell {map_hits[0]}."
    )


if __name__ == "__main__":
    main()
