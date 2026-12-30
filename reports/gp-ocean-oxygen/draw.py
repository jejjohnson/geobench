"""The figures of the page on Vecchia's approximation. Nothing is fitted here.

    pixi run dvc repro reports/gp-ocean-oxygen/dvc.yaml:draw

Writes `html/<figure>.html`, one figure a file, and `html/vecchia.mjs`, the module with every figure that pyrox's page
loads (`docs/gp/figures/vecchia.mjs`). The small tools that draw a slider, a plot or a legend, and the styles, are the
introduction's (`../gp-four-forms/`).
"""

import json
from pathlib import Path

import numpy as np

from geobench.tutorials.figures import (
    figure_module,
    pack,
    rounded,
    with_data,
    write_figures,
)
from geobench.tutorials.settings import read_settings


CONFIG = read_settings(__file__)


HERE = Path(__file__).resolve().parent
INTRO, KUROSHIO = HERE.parent / "gp-four-forms", HERE.parent / "gp-many-functions"
BORROWED = {
    KUROSHIO / "many.js": ("range", "spaced", "choose"),
}
FIGURES = {
    "data": "Fifty years of water bottles",
    "listen": "Who a bottle listens to",
    "order": "Who comes first",
    "matrix": "A sparse precision without a mesh",
    "section": "A section at 110° W from a few neighbours",
    "judge": "The kernel we meant and the kernel we got",
    "cost": "Memory and work",
    "result": "Where the water without oxygen begins",
}
LEVELS = CONFIG["levels"]
CRUISE = CONFIG["cruise"]  # along about 110° W, November 2016 to January 2017
WEST, EAST, SOUTH, NORTH = (
    CONFIG["west"],
    CONFIG["east"],
    CONFIG["south"],
    CONFIG["north"],
)  # the patch of explain.py
TOY = CONFIG["toy"]  # bottles in the little matrices


def rank(order):
    out = np.empty(len(order), int)
    out[order] = np.arange(len(order))
    return out


def squares(d, low, high):
    """The mean oxygen between two depths in squares of 2°, 255 where there is none; and two counts."""
    m = (d["depth"] >= low) & (d["depth"] <= high)
    cell = np.floor((d["latitude"] + 30) / 2).clip(0, 29) * 70 + np.floor(
        (d["longitude"] - 150) / 2
    ).clip(0, 69)
    n = np.bincount(cell[m].astype(int), minlength=2100)
    total = np.bincount(cell[m].astype(int), d["oxygen"][m], minlength=2100)
    return (
        pack(
            np.where(n > 0, (total / np.maximum(n, 1)).clip(0, 250), 255).round(), "u1"
        ),
        int(m.sum()),
        int((n > 0).sum()),
    )


def little(patch, theta):
    """48 bottles around 8° N, 105° W and 300 m, spread out."""
    scaled = np.stack(
        [
            (patch["longitude"] - 255) * 111.2 / theta["east"],
            (patch["latitude"] - 8) * 111.2 / theta["north"],
            (patch["depth"] - 300) / theta["down"],
        ],
        1,
    )
    near = np.flatnonzero((scaled**2).sum(1) < 0.75**2)
    chosen = scaled[
        some := np.random.default_rng(CONFIG["seed"]).choice(near, TOY, replace=False)
    ]
    order, gap = [0], ((chosen - chosen[0]) ** 2).sum(1)
    while len(order) < TOY:
        gap[order[-1]] = -1
        order.append(int(gap.argmax()))
        gap = np.minimum(gap, ((chosen - chosen[order[-1]]) ** 2).sum(1))
    return some[order].tolist()


def figure_data():
    theta = json.loads((HERE / "fits/settings.json").read_text())["settings"]
    explain = json.loads((HERE / "fits/explain.json").read_text())
    arrays, maps = np.load(HERE / "fits/explain.npz"), np.load(HERE / "fits/maps.npz")
    d = dict(np.load(HERE / "data/bottles.npz"))
    levels = {name: squares(d, *between) for name, between in LEVELS.items()}
    inside = (
        (d["longitude"] >= WEST)
        & (d["longitude"] <= EAST)
        & (d["latitude"] >= SOUTH)
        & (d["latitude"] <= NORTH)
    )
    patch = {name: column[inside] for name, column in d.items()}
    n = int(inside.sum())
    assert n == explain["bottles"]  # the same patch as in explain.py
    cruise = d["cruise"] == CRUISE
    share = np.round(100 * maps["share"])
    return dict(
        bottles=len(d["depth"]), settings=theta, N=n,
        lon=pack(np.trunc((patch["longitude"] - WEST) * 2000), "<u2"), lat=pack(np.trunc((patch["latitude"] - SOUTH) * 2000), "<u2"), dep=pack(np.trunc(patch["depth"] * 20), "<u2"),
        stat=pack(np.unique(patch["cruise"].astype(int) * 10_000 + patch["station"].astype(int), return_inverse=True)[1], "<u2"),
        spread=pack(rank(arrays["spread"]), "<u2"), random=pack(rank(arrays["random"]), "<u2"),
        cells=[one[0] for one in levels.values()], levels=[[name, *one[1:]] for name, one in levels.items()],
        sec=dict(lat=rounded(d["latitude"][cruise], 2), dep=np.rint(d["depth"][cruise]).astype(int).tolist(), o=np.rint(d["oxygen"][cruise]).astype(int).tolist(), stations=len(np.unique(d["station"][cruise]))),
        toy=little(patch, theta), maps={k: pack(np.trunc((arrays[f"map_{k}"][0] + arrays["profile"]).clip(-20, 250) * 10), "<i2") for k in ("exact", *map(str, explain["counts"]))},
        ms=explain["counts"], kl={k: rounded(v, 1) for k, v in explain["kl"].items() if k in ("spread", "random", "depth")},
        pr=explain["pair_r"], pk=explain["pair_k"], pair={k: rounded(v, 3) for k, v in explain["gap"].items()},
        rmse=rounded(explain["map"]["off"], 2), sd=rounded(explain["map"]["bar"], 2), sdx=round(explain["map"]["exact_bar"], 2),
        layer={k: pack(np.nan_to_num(maps[k], nan=-1).round(), "<i2") for k in ("top", "low", "high")} | dict(share=pack(share, "<i2")),
        land=json.loads((HERE / "data/land.json").read_text()),
    )  # fmt: skip


if __name__ == "__main__":
    module = with_data(
        figure_module(
            INTRO / "start.js", "gp_vecchia.md", [HERE / "oxygen.js"], BORROWED
        ),
        figure_data(),
    )
    print(write_figures(HERE / "html", "vecchia", module, FIGURES, INTRO / "start.css"))
