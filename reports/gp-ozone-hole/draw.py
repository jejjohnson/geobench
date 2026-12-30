"""The figures of the page on low rank, from the saved fits. Nothing is fitted here.

    pixi run dvc repro reports/gp-ozone-hole/dvc.yaml:draw

Writes `html/<figure>.html`, one figure a file, and `html/lowrank.mjs`, the module with every figure that pyrox's page
loads (`docs/gp/figures/lowrank.mjs`). The small tools that draw a slider, a plot or a legend, and the styles, are the
introduction's (`../gp-four-forms/start.js` and `start.css`), and a few more come from `../gp-many-functions/many.js`
and `../gp-two-coasts/graph.js`.
"""

import json

import numpy as np
from model import HERE

from geobench.tutorials.figures import figure_module, pack, with_data, write_figures
from geobench.tutorials.settings import read_settings


CONFIG = read_settings(__file__)


INTRO, KUROSHIO = HERE.parent / "gp-four-forms", HERE.parent / "gp-many-functions"
COASTS = HERE.parent / "gp-two-coasts"
BORROWED = {
    INTRO / "start.js": ("cholesky",),
    KUROSHIO / "many.js": ("unpack", "range", "spaced", "choose", "rgb"),
    COASTS / "graph.js": ("mix", "onTheme", "scale"),
}
PAIRS = CONFIG["pairs"]  # the pairs of orbits that the figure shows
AREAS = CONFIG["areas"]  # million km², and the number of bars
FIGURES = {
    "data": "The ozone hole on 1 October 2024",
    "waves": "Rings and waves as a prior",
    "kernel": "A kernel seen through a few places",
    "ring": "The error bar where nobody looked",
    "weights": "Interpolation from a grid",
    "compare": "How far from the kernel that we meant",
    "cost": "Memory and work against the number of readings",
    "shared": "How far an orbit shares its error",
    "result": "The whole day, and the size of the hole",
    "hidden": "14 hidden orbits",
}


def colours(field):
    """Steps of 1.5 DU from 100 DU; 255 where there is nothing."""
    return pack(
        np.where(
            np.isfinite(field),
            np.clip(np.round((np.nan_to_num(field) - 100) / 1.5), 0, 254),
            255,
        ),
        np.uint8,
    )


def rounded(rows, names, digits=3):
    return [{name: round(row[name], digits) for name in names} for row in rows]


def whole_day():
    said, saved = (
        json.loads((HERE / "fits/day.json").read_text()),
        np.load(HERE / "fits/day.npz"),
    )
    low, high, bars = AREAS
    out = dict(range=[low, high], maps={}, hist={}, rows={})
    for kind in ("alone", "shared"):
        mean, sd, _ = saved[f"kiss_200_{kind}"]
        out["maps"][kind] = dict(
            mean=colours(mean),
            sd=pack(np.clip(np.round(np.nan_to_num(sd) * 10), 0, 255), np.uint8),
        )
        out["hist"][kind] = np.histogram(
            saved[f"areas_kiss_200_{kind}"], bars, (low, high)
        )[0].tolist()
        row = next(
            row
            for row in said["rows"]
            if row["prior"] == "kiss_200" and row["errors"] == kind
        )
        out["rows"][kind] = {
            name: round(row[name], 3) for name in ("mean", "bar", "low", "high", "sd")
        }
    return out


def shared_errors():
    said, gaps = (
        json.loads((HERE / "fits/shared.json").read_text()),
        np.load(HERE / "fits/shared.npz")["gaps"],
    )
    maps = [
        dict(
            first=k + 1,
            rms=round(said["by_pair"][k], 1),
            map=pack(
                np.where(
                    np.isfinite(gaps[k]),
                    np.clip(np.round(np.nan_to_num(gaps[k])), -127, 127),
                    -128,
                ),
                np.int8,
            ),
        )
        for k in PAIRS
    ]
    return dict(
        far=said["far"], rho=said["correlation"], reach=said["reach"], maps=maps
    )


def hidden_orbits():
    rows = json.loads((HERE / "fits/hidden.json").read_text())["rows"]
    ways = dict(
        latitude="latitude",
        thousandth="thousandth_alone",
        alone="kiss_200_alone",
        shared="kiss_200_shared",
    )
    return {
        name: dict(
            rmse=round(rows[way]["rmse"], 1),
            by=np.round(rows[way]["by_orbit"], 1).tolist(),
        )
        for name, way in ways.items()
    }


def figure_data():
    said, saved = (
        json.loads((HERE / "fits/explain.json").read_text()),
        np.load(HERE / "fits/explain.npz"),
    )
    inside = np.isfinite(np.load(HERE / "fits/day.npz")["kiss_200_shared"][0])
    kiss = [
        dict(
            cubic=cubic,
            h=row["a"],
            G=row["G"],
            gap=round(row[gap], 3),
            kl=round(row["kl"], 3),
            rms=round(row["rms"], 3),
        )
        for cubic, gap in ((0, "gap_linear"), (1, "gap"))
        for row in said["kiss"]
    ]
    day = whole_day()
    day["counted"] = said["counted"]
    return dict(
        N=said["N"], rim=round(said["rim"], 1), land=json.loads((HERE / "data/land.json").read_text()), norb=[int(n) for n in np.bincount(np.load(HERE / "data/ozone.npz")["orbit"])],
        cell=colours(np.where(saved["count"] > 0, saved["mean"], np.nan)), orbs=[pack(bits, np.uint8) for bits in saved["seen"]],
        waves=[dict(M=row["M"], rms=round(row["rms"], 1), map=colours(np.where(inside, field, np.nan))) for row, field in zip(said["waves"], saved["waves"], strict=True)],
        ny=rounded(said["nystrom"], ("M", "a", "kl", "rms", "lost")), fitc=rounded(said["fitc"], ("M", "kl", "rms")), kiss=kiss, ring=said["ring"],
        shared=shared_errors(), day=day, hidden=hidden_orbits(),
    )  # fmt: skip


if __name__ == "__main__":
    module = with_data(
        figure_module(
            INTRO / "start.js", "gp_lowrank.md", [HERE / "ozone.js"], BORROWED
        ),
        figure_data(),
    )
    print(write_figures(HERE / "html", "lowrank", module, FIGURES, INTRO / "start.css"))
