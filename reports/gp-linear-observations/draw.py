"""The figures of linear observations, from the saved fits. Nothing is fitted here.

    pixi run dvc repro reports/gp-linear-observations/dvc.yaml:draw

Writes `html/<figure>.html`, one figure a file, and `html/linear.mjs`, the module with every figure that
pyrox's page loads (`docs/gp/figures/linear.mjs`). The small tools that draw a slider, a plot or a legend,
and the styles, are the introduction's (`../gp-four-forms/`); the colours of a map are the Kuroshio's
(`../gp-many-functions/many.js`).
"""

import numpy as np
import pandas as pd
from fit import LINE_NORTH, ON_PAGE, SHOWN, measured_errors
from model import HERE, Blurred, Day, Sea, tables, to_km

from geobench.tutorials.figures import (
    figure_module,
    pack,
    rounded,
    with_data,
    write_figures,
)
from geobench.tutorials.kernels import matern
from geobench.tutorials.settings import read_settings


CONFIG = read_settings(__file__)


INTRO, KUROSHIO = HERE.parent / "gp-four-forms", HERE.parent / "gp-many-functions"
FIGURES = {
    "start": "Microwave pixels next to the ice",
    "matrix": "One covariance for four kinds of readings",
    "beam": "What a footprint does",
    "edge": "The edge of the ice as a reading",
    "slope": "A front is a slope",
    "maps": "Four maps of 21 March",
}
BORROWED = {
    KUROSHIO / "many.js": (
        "unpack",
        "range",
        "spaced",
        "choose",
        "rgb",
        "palette",
        "css",
        "spot",
    ),
}
SEA_KM = CONFIG["sea_km"]  # the sea of the footprint's figure
BESIDE = CONFIG[
    "beside"
]  # km: how far from the line a reading may be to be shown with it


def scaled(values, scale=1):
    """Whole numbers in base64, and their scale."""
    return dict(v=pack(values, scale=scale), s=scale)


def open_npz(name):
    with np.load(HERE / "fits" / name) as saved:
        return {key: saved[key] for key in saved.files}


def four_kinds(size, wide, along):
    """Correlations of values, pixels, edge points and slopes at the same places on a line."""
    blurred, step = Blurred(wide), 1e-2
    gap = along[:, None] - along[None]
    d = np.abs(gap)

    def slope(f):
        return (f(np.abs(gap + step)) - f(np.abs(gap - step))) / (2 * step)

    point, pixel, both = (lambda r: matern(r, wide, 2.5)), blurred.one, blurred.two
    bend = (
        -(point(np.abs(gap + step)) - 2 * point(d) + point(np.abs(gap - step)))
        / step**2
    )
    left = {
        ("p", "p"): point(d),
        ("p", "a"): pixel(d),
        ("a", "a"): both(d),
        ("s", "p"): slope(point),
        ("s", "a"): slope(pixel),
        ("s", "s"): bend,
    }
    kinds = ("p", "a", "p", "s")
    whole = np.block(
        [[left[r, c] if (r, c) in left else left[c, r].T for c in kinds] for r in kinds]
    )
    scale = np.sqrt(np.diag(whole))
    return whole / np.outer(scale, scale)


def figure_data():
    day, maps, line = Day(tables(), SHOWN), open_npz("maps.npz"), open_npz("line.npz")
    scores = (
        pd.read_csv(HERE / "fits/scores.csv").query("day == @SHOWN").set_index("model")
    )
    edges = pd.read_csv(HERE / "fits/edge.csv").sort_values("edge_sd", ascending=False)
    at = to_km(maps["lon"], maps["lat"])
    grid = {
        f"{name}_{what}": scaled(
            maps[f"{name}_{what}"], 10000 if what == "front" else 1000
        )
        for name in ON_PAGE
        for what in ("mean", "sd", "front")
    }
    for name in ON_PAGE:
        row = scores.loc[name]
        sea = Sea(day.x, day.y, day.edge, name, measured_errors(SHOWN))
        sea.settings = row[["size", "width_km"]].to_numpy(float)
        sea.L, sea.white, sea.ones, sea.mean, _ = sea.solve(
            np.log(np.r_[sea.settings, np.nan_to_num(row["noise"], nan=1.0)])
        )
        grid[f"{name}_at"] = scaled(sea.predict(day.s)[0], 1000)

    near_line = day.line[np.abs(day.line[:, 1] - LINE_NORTH) < 15]
    ice = np.interp(
        LINE_NORTH, *near_line[np.argsort(near_line[:, 1])].T[::-1]
    )  # where the line leaves the ice
    x = line["east"] - ice
    order = np.argsort(-line["edge_sd"])

    def beside(at_, values):
        here = (
            (np.abs(at_[:, 1] - LINE_NORTH) < BESIDE)
            & (at_[:, 0] < line["east"][-1])
            & np.isfinite(values)
        )
        return [
            [round(float(a), 1), round(float(b), 4)]
            for a, b in zip(at_[here, 0] - ice, values[here], strict=True)
        ]

    full, d = np.arange(0, 101, 5), np.arange(0, 201, 5.0)
    blurs = [Blurred(SEA_KM, max(f, 1e-3) / 2.35482) for f in full]
    match = pd.read_csv(HERE / "fits/blur.csv").pivot(
        index="footprint_km", columns="day", values="spread"
    )
    size, wide = scores.loc["averages_edge", ["size", "width_km"]]
    matrix = four_kinds(size, wide, np.arange(14) * 25.0)
    blocks = np.abs(matrix).reshape(4, 14, 4, 14).max((1, 3))
    return dict(
        pixels=dict(x=scaled(day.x[:, 0], 10), y=scaled(day.x[:, 1], 10), t=scaled(day.y, 100)),
        infrared=dict(x=scaled(day.s[:, 0], 10), y=scaled(day.s[:, 1], 10), t=scaled(day.t, 100)),
        ice=rounded(day.ice, 0), land=rounded(day.land, 0), edge=rounded(day.edge, 1),
        grid=dict(x=scaled(at[:, 0], 10), y=scaled(at[:, 1], 10), w=scaled(11.12 * np.cos(np.radians(maps["lat"])), 100)),
        maps=grid,
        scores={name: dict(rms=float(scores.loc[name, "rms_all"]), inside=float(scores.loc[name, "inside_all"])) for name in ON_PAGE},
        matrix=dict(places=14, values=scaled(matrix, 1000), largest=rounded(blocks, 3)),
        beam=dict(one=[rounded(b.one(d), 4) for b in blurs], two=[rounded(b.two(d), 4) for b in blurs], full=match.index.tolist(), match={str(k): rounded(v, 4) for k, v in match.items()}),
        line=dict(
            x=rounded(x, 1), pixels=beside(day.x, day.y), infrared=beside(day.s, day.t), slopes=beside(day.s, day.slope_seen()[:, 0]),
            edge=dict(sd=[None if np.isinf(v) else float(v) for v in edges["edge_sd"]], mean=rounded(line["edge_mean"][order], 3), band=rounded(line["edge_band"][order], 3), error=rounded(edges["rms_ice"], 3), inside=rounded(edges["inside_ice"], 3)),
            models={name: {what: rounded(line[f"{name}_{what}"], 4) for what in ("mean", "sd", "slope", "slope_sd")} for name in ON_PAGE},
        ),
    )  # fmt: skip


if __name__ == "__main__":
    module = with_data(
        figure_module(
            INTRO / "start.js", "gp_linear.md", [HERE / "linear.js"], BORROWED
        ),
        figure_data(),
    )
    print(write_figures(HERE / "html", "linear", module, FIGURES, INTRO / "start.css"))
