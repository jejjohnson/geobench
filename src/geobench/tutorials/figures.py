"""The interactive figures of a tutorial page: one JavaScript module with its numbers in
it, which the page loads, and one HTML file a figure, to look at them alone."""

from __future__ import annotations

import base64
import json
import re
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np


PAGE = """<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>{title}</title>
<style>
{css}
body {{ background: var(--paper); color: var(--ink); margin: 1.2rem auto; padding: 0 16px; max-width: 48rem; }}
h1 {{ font: 600 1.15rem var(--display); }}
</style>
</head>
<body>
<h1>{title}</h1>
<div id="figure"></div>
<script type="module">
{script}
figures.render({{ model: new Map({model}), el: document.getElementById("figure") }});
</script>
</body>
</html>
"""  # noqa: E501


def pack(
    values: Any,
    kind: Any = "i2",
    *,
    scale: float = 1,
    zero: float = 0.0,
    missing: int | None = None,
) -> str:
    """Numbers in base64, as the figures' ``unpack`` reads them.

    q = round((v − zero) · scale), for the kinds that hold whole numbers.

    Args:
        values: v, of any shape, row by row.
        kind: The type of q, of the kind that the browser's array has. A floating
            type keeps v as it is.
        scale: How many steps of q one unit of v has.
        zero: The value that q = 0 stands for.
        missing: What q is where v is not finite.

    Raises:
        ValueError: If a number does not fit in ``kind``, or v is not finite and there
            is no ``missing``.

    Examples:
        >>> pack([0.5, -0.25], "i1", scale=4)
        'Av8='
    """
    if not np.issubdtype(kind, np.integer):
        return base64.b64encode(np.asarray(values, kind).tobytes()).decode()
    whole = np.round((np.asarray(values, float) - zero) * scale)
    if missing is not None:
        whole = np.where(np.isfinite(whole), whole, missing)
    limits = np.iinfo(kind)
    if not np.all((whole >= limits.min) & (whole <= limits.max)):
        raise ValueError(f"a number does not fit in {np.dtype(kind)}")
    return base64.b64encode(whole.astype(kind).tobytes()).decode()


def rounded(values: Any, digits: int) -> Any:
    """Nested lists of numbers with so many decimals, None where one is not finite.

    Examples:
        >>> rounded([1.234, np.nan], 1)
        [1.2, None]
    """
    short = np.round(np.asarray(values, float), digits)
    return np.where(np.isfinite(short), short, None).tolist()


def borrowed_code(file: Path, names: Sequence[str]) -> str:
    """The one-line functions and constants ``names`` of a JavaScript file.

    Raises:
        KeyError: If the file has no line that starts with one of them.
    """
    text = file.read_text(encoding="utf-8")
    lines = []
    for name in names:
        found = re.search(rf"^(?:const|function) {name}\b.*$", text, re.M)
        if found is None:
            raise KeyError(f"{file} has no line for {name!r}")
        lines.append(found[0])
    return "\n".join(lines)


def figure_module(
    tools: Path,
    pages: str,
    drawing: Sequence[Path],
    borrowed: Mapping[Path, Sequence[str]] | None = None,
) -> str:
    """The module of a report's figures, with ``__DATA__`` where its numbers go.

    It holds the palette and the small tools (a slider, a plot, a legend) of the first
    tutorial, the lines borrowed from other reports, the report's own drawing code, and
    the ``render`` function that a page calls.

    Args:
        tools: The first tutorial's JavaScript, ``reports/gp-four-forms/start.js``.
        pages: The page that shows the figures (``gp_vi.md``), or a pattern for several.
        drawing: The files of drawing code, the report's own last.
        borrowed: The names of one-line functions, by the file they are in.
    """
    first = tools.read_text(encoding="utf-8")
    palette = re.search(r"^const COLOURS = `.*?`;$", first, re.S | re.M)
    if palette is None:
        raise KeyError(f"{tools} has no COLOURS")
    small = first[first.index("// ---- small tools") : first.index("// ---- the model")]
    # `place` is only for the first tutorial's ring
    small = re.sub(r"^const place = .*\n", "", small, flags=re.M)
    shown = f"the '{pages}' pages" if "*" in pages else f"'{pages}'"
    report = drawing[-1].resolve().parent.name
    return "\n".join(
        [
            f"// The figures of {shown}: "
            f"written by geobench's reports/{report}/draw.py.",
            "const DATA = JSON.parse(`__DATA__`);",
            palette[0],
            small,
            *(borrowed_code(file, names) for file, names in (borrowed or {}).items()),
            *(file.read_text(encoding="utf-8") for file in drawing),
            first[first.index("export default") :],
        ]
    )


def with_data(module: str, data: Any, *, ascii_only: bool = True) -> str:
    """The module with its numbers in it.

    Raises:
        ValueError: If a number is not finite, which JSON does not have.
    """
    numbers = json.dumps(
        data, separators=(",", ":"), allow_nan=False, ensure_ascii=ascii_only
    )
    return module.replace("__DATA__", numbers)


def figure_page(title: str, module: str, style: Path, model: Mapping[str, Any]) -> str:
    """The HTML page of one figure.

    Args:
        title: Its title.
        module: The module with its numbers.
        style: The style sheet of the figures.
        model: What ``render`` is told: which figure, and its text for a reader who
            does not see it.
    """
    return PAGE.format(
        title=title,
        css=style.read_text(encoding="utf-8").replace(":host", ":root"),
        script=module.replace("export default", "const figures ="),
        model=json.dumps([[key, value] for key, value in model.items()]),
    )


def write_figures(
    folder: Path, name: str, module: str, figures: Mapping[str, str], style: Path
) -> dict[str, int]:
    """Write ``<name>.mjs``, which the page loads, and an HTML file for each figure.

    Args:
        folder: Where they go; it is made if it is not there.
        name: The name of the module.
        module: The module with its numbers.
        figures: The title of each figure.
        style: The style sheet of the figures.

    Returns:
        The size of each file [bytes].
    """
    folder.mkdir(exist_ok=True)
    files = {f"{name}.mjs": module}
    for figure, title in figures.items():
        model = {"figure": figure, "alt": title}
        files[f"{figure}.html"] = figure_page(title, module, style, model)
    for file, text in files.items():
        (folder / file).write_text(text, encoding="utf-8")
    return {file: (folder / file).stat().st_size for file in files}
