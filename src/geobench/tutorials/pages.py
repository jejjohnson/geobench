"""The figures of a tutorial's page, all written in one call."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from geobench.tutorials.figures import figure_module, with_data, write_figures


def write_page(
    report: Path,
    name: str,
    page: str,
    bench: Path,
    figures: Mapping[str, str],
    data: Any,
    *,
    drawing: Sequence[Path],
    borrowed: Mapping[Path, Sequence[str]] | None = None,
) -> dict[str, int]:
    """Write a page's figures twice: for the page, and for the browser of the docs.

    The tools and the style are those of the first tutorial, ``gp-four-forms``, which
    lies beside the report.

    Args:
        report: The folder of the report. The page loads ``html/<name>/<name>.mjs``.
        name: The name of the module.
        page: The page that shows the figures (``gp_vi.md``).
        bench: The folder of the same figures in the browser.
        figures: The title of each figure.
        data: The numbers of the figures, as JSON can hold them.
        drawing: The files of drawing code, the page's own last.
        borrowed: The names of one-line functions, by the file they are in.

    Returns:
        The size of each file [bytes].
    """
    first = report.parent / "gp-four-forms"
    module = with_data(figure_module(first / "start.js", page, drawing, borrowed), data)
    (report / "html").mkdir(exist_ok=True)
    bench.parent.mkdir(parents=True, exist_ok=True)
    write_figures(bench, name, module, figures, first / "start.css")
    return write_figures(
        report / "html" / name, name, module, figures, first / "start.css"
    )
