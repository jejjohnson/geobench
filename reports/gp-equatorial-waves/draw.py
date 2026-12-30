"""The figures of the equatorial waves, from the saved fits. Nothing is fitted here.

    pixi run dvc repro reports/gp-equatorial-waves/dvc.yaml:draw

Writes `html/<figure>.html`, one figure a file, and `html/waves.mjs`, the module with every figure that
pyrox's page loads (`docs/gp/figures/waves.mjs`). The small tools that draw a plot or a legend, and the
styles, are the introduction's (`../gp-four-forms/start.js` and `start.css`).
"""

import base64
import datetime as dt
import json

import numpy as np
import pandas as pd
from fit import ALL, FIRST, WINDOW
from model import HERE, NOISE, WAVES, anomalies, grid, in_box, readings, spectra

from geobench.tutorials.figures import figure_module, pack, with_data, write_figures
from geobench.tutorials.settings import read_settings


CONFIG = read_settings(__file__)


INTRO = HERE.parent / "gp-four-forms"
FIGURES = {
    "start": "The clouds around the equator, day by day",
    "spectra": "Five parts in the plane of waves",
    "share": "Who gets which wave",
    "split": "The clouds, taken apart",
    "ahead": "Thirty days ahead",
}
JANUARY = (dt.date(*CONFIG["january"]) - FIRST).days
LONG, LON = (
    CONFIG["long"],
    CONFIG["lon"],
)  # days and boxes of the grid on which the figures of the model are drawn
SIDE, ROWS, CELL = (
    CONFIG["side"],
    CONFIG["rows"],
    CONFIG["cell"],
)  # the plane of waves: -15 to 15 around the Earth, 41 rows of 0.005 cycles a day


def small(values, step):
    """Whole steps in one byte each."""
    whole = np.round(np.asarray(values, float) / step)
    assert np.abs(whole).max() < 128
    return base64.b64encode(whole.astype(np.int8).tobytes()).decode()


def cells(table):
    """The mean of a table (frequencies of the first half, waves as in the FFT of a row with f > 0) over the squares."""
    n = 2 * (len(table) - 1)
    f = np.arange(len(table)) / n
    row = np.floor(f / CELL + 0.5).astype(int)
    waves = np.stack([table[:, -j % LON] for j in range(-SIDE, SIDE + 1)], axis=1)
    return np.stack([waves[(row == r) & (f > 0)].mean(axis=0) for r in range(ROWS)])


def figure_data():
    s = json.loads((HERE / "fits/settings.json").read_text())["settings"]
    with (
        np.load(HERE / "fits/parts.npz") as fit,
        np.load(HERE / "fits/hidden.npz") as hidden,
    ):
        days = slice(JANUARY - WINDOW.start, JANUARY - WINDOW.start + 180)
        maps = {"y": small(fit["y"][days], 1)} | {
            k: small(fit[k][days], 0.5) for k in (*ALL, *(f"box_{k}" for k in WAVES))
        }
        ahead = dict(
            came=small(hidden["came"][20:], 1), said=small(hidden["said"], 0.5)
        )
    case = pd.read_csv(HERE / "fits/case.csv").iloc[0]
    pick = [
        int(case["lon"] // 3),
        (dt.date.fromisoformat(case["day"]) - FIRST).days - JANUARY,
    ]
    m, w = grid(LONG, LON)
    half, tables = LONG // 2 + 1, spectra(s, m, w)
    kernels = {k: np.fft.ifft2(v).real for k, v in tables.items()}
    near = np.ix_(np.arange(-40, 41), np.arange(-60, 61, 2))
    Y = anomalies(readings())
    power = np.abs(np.fft.fft2(Y, norm="ortho")[: len(Y) // 2 + 1]) ** 2
    waves = lambda table: cells(table[:half])  # noqa: E731
    return dict(
        maps=maps, ahead=ahead, pick=pick, bars=json.loads((HERE / "fits/bars.json").read_text())["bars"], noise=s[NOISE] ** 2,
        plane={k: pack(waves(v), "f4") for k, v in tables.items()}, seen=pack(cells(power), "f4"),
        boxes={k: small(waves(in_box(k, m, w).astype(float)) > 0.5, 1) for k in WAVES},
        mm={k: pack([v[:, j % LON].mean() for j in range(-SIDE, SIDE + 1)], "f4") for k, v in tables.items()},
        ww={k: pack(waves(np.repeat(v.mean(axis=1, keepdims=True), LON, axis=1))[:, 0], "f4") for k, v in tables.items()},
        cov={k: pack(v[near], "f4") for k, v in kernels.items()},
    )  # fmt: skip


if __name__ == "__main__":
    module = with_data(
        figure_module(INTRO / "start.js", "gp_waves.md", [HERE / "waves.js"]),
        figure_data(),
    )
    print(write_figures(HERE / "html", "waves", module, FIGURES, INTRO / "start.css"))
