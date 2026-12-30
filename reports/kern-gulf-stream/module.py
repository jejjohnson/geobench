"""Puts the figures of a kernel tutorial together: the tools of other reports, this report's drawing code, and its numbers.

Every report of the kernel series imports it. The small tools that draw a slider, a plot or a legend, and the styles, are the
GP introduction's (`../gp-four-forms/start.js` and `start.css`), a few more come from the GP reports in `BORROWED`, and
`kern.js` here holds what the kernel pages share.
"""

from pathlib import Path

from geobench.tutorials.figures import figure_module, pack, with_data, write_figures


HERE = Path(__file__).parent
REPORTS = HERE.parent
INTRO = REPORTS / "gp-four-forms"
BORROWED = {
    REPORTS / "gp-every-unknown/unknowns.js": ("dotted",),
    REPORTS / "gp-three-approximations/approx.js": ("backward",),
    REPORTS / "gp-many-functions/many.js": (
        "unpack",
        "range",
        "spaced",
        "choose",
        "rgb",
    ),
    REPORTS / "gp-two-coasts/graph.js": ("mix", "onTheme", "scale"),
    REPORTS / "gp-ozone-hole/ozone.js": ("halves",),
    REPORTS / "gp-red-tide/zoo.js": ("quiet",),
    INTRO / "start.js": ("cholesky", "forward", "normals"),
}
__all__ = ["pack", "write"]


def write(folder, name, figures, data, shared=()):
    """`html/<figure>.html`, one figure a file, and `html/<name>.mjs`, the module that kernellib's page loads. `shared` are more files of drawing code."""
    drawing = [HERE / "kern.js", *shared, folder / f"{name}.js"]
    module = with_data(
        figure_module(INTRO / "start.js", f"kern_{name}.md", drawing, BORROWED), data
    )
    print(write_figures(folder / "html", name, module, figures, INTRO / "start.css"))
