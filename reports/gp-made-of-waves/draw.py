"""The figures of the page on priors made of waves, from the saved fits. Nothing is fitted here.

    pixi run dvc repro reports/gp-made-of-waves/dvc.yaml:draw

Writes `html/<figure>.html`, one figure a file, and `html/features.mjs`, the module with every figure that pyrox's page
loads (`docs/gp/figures/features.mjs`). The small tools that draw a slider, a plot or a legend, and the styles, are the
introduction's (`../gp-four-forms/`), and four more come from the Kuroshio's (`../gp-many-functions/many.js`).
"""

import json

import numpy as np
from model import CENTRE, HERE, readings

from geobench.tutorials.figures import figure_module, pack, with_data, write_figures
from geobench.tutorials.settings import read_settings


CONFIG = read_settings(__file__)


INTRO, KUROSHIO = HERE.parent / "gp-four-forms", HERE.parent / "gp-many-functions"
BORROWED = {
    KUROSHIO / "many.js": ("unpack", "range", "spaced", "choose"),
}
FIGURES = {
    "data": "A stormy week, felt by barometers",
    "waves": "Waves drawn at random, and waves of a box",
    "edge": "How wide the box is",
    "gap": "The kernel, from a few waves",
    "patch": "One hour, exactly and from waves",
    "errors": "What the waves lose",
    "result": "The week on one map",
    "hidden": "Hide a barometer, and predict it",
    "cost": "What it costs",
}
HOUR, EVERY = (
    CONFIG["hour"],
    CONFIG["every"],
)  # the hour that is solved in the browser, and every so many hours of the slider
SHOWN = CONFIG["shown"]  # hidden barometers


def places():
    """Latitude and longitude of the readings that passed the buddy check."""
    with np.load(HERE / "data/pressure.npz") as data:
        good = ~data["strange"]
        return data["lat"][good], data["lon"][good]


def hidden_ones(lat, lon, hour, hpa, station):
    """Barometers with a reading in every hour but a few, evenly from west to east, and what three ways say about them."""
    names, many = np.unique(station, return_counts=True)
    full = names[many >= 180]
    order = full[np.argsort([np.median(lon[station == name]) for name in full])]
    found = []
    with np.load(HERE / "fits/hidden.npz") as saved:
        ways = {way: saved[way] for way in ("fixed_small", "fixed_large", "hours")}
    for name in order[np.linspace(0, len(order) - 1, SHOWN).round().astype(int)]:
        mine = np.flatnonzero(station == name)
        mine = mine[np.argsort(hour[mine])]
        one = dict(
            place=f"{np.median(lat[mine]):.0f}° N, {-np.median(lon[mine]):.0f}° W",
            hour=hour[mine].astype(int).tolist(),
            measured=hpa[mine].round(1).tolist(),
        )
        found.append(
            one
            | {
                way: ways[way][:, mine].round(2).astype(float).round(2).tolist()
                for way in ways
            }
        )
    return found


def figure_data():
    where, hpa, station = readings()
    (lat, lon), hour = places(), where[:, 2] + CENTRE
    shown = np.flatnonzero(hour % EVERY == 0)
    shown = shown[np.argsort(hour[shown], kind="stable")]
    lows = [
        np.flatnonzero(hour == t)[hpa[hour == t].argmin()] for t in range(0, 192, EVERY)
    ]
    compare = json.loads((HERE / "fits/compare.json").read_text())
    now = hour == HOUR
    with np.load(HERE / "fits/week.npz") as week:
        mean, sd = week["mean"], week["sd"]
    return dict(
        mean=round(float(hpa.mean()), 1), land=json.loads((HERE / "data/land.json").read_text()),
        lat=pack(lat[shown] - 22, scale=1000, kind=np.uint16), lon=pack(lon[shown] + 180, scale=1000, kind=np.uint16),
        h=pack(hour[shown], kind=np.uint8), p=pack(hpa[shown] - 900, scale=10, kind=np.uint16),
        hour=np.stack([lat[now], lon[now], hpa[now]], axis=1).round(2).tolist(),
        low=[[round(float(v[i]), 2) for v in (lat, lon, hpa)] for i in lows],
        err={kind: {way: [[row[0], *(float(f"{v:.4g}") for v in row[1:3])] for row in compare[kind][way]] for way in ("fixed", "random")} for kind in ("rbf", "m52", "m12")},
        week=dict(shape=mean.shape[1:], mean=pack(np.clip(mean, 945, 1047) - 945, scale=2.5, kind=np.uint8), sd=pack(np.minimum(sd, 6.3), scale=40, kind=np.uint8)),
        hidden=hidden_ones(lat, lon, hour, hpa, station),
    )  # fmt: skip


if __name__ == "__main__":
    module = with_data(
        figure_module(
            INTRO / "start.js", "gp_features.md", [HERE / "waves.js"], BORROWED
        ),
        figure_data(),
    )
    print(
        write_figures(HERE / "html", "features", module, FIGURES, INTRO / "start.css")
    )
