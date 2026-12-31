"""The figures of chapter 8's pages, a module for each page.

    pixi run dvc repro reports/kern-edge-of-track/dvc.yaml:draw

`../kern-gulf-stream/module.py` writes `html/<figure>.html` and `html/<page>.mjs`.
"""

import json
import sys

import numpy as np
from track import HERE

from geobench.tutorials.settings import read_settings


sys.path.insert(1, str(HERE.parent / "kern-gulf-stream"))
from module import pack, write  # noqa: E402


CONFIG = read_settings(__file__)
CELL = CONFIG["cell"]
(WEST, EAST), (SOUTH, NORTH) = CONFIG["longitudes"], CONFIG["latitudes"]
SHAPE = round((NORTH - SOUTH) / CELL), round((EAST - WEST) / CELL)


def on_map(values, lat, lon):
    """The mean of the looks in each cell, northernmost row first, times 100, and -1 where there is none."""
    row = np.clip(((NORTH - lat) / CELL).astype(int), 0, SHAPE[0] - 1)
    col = np.clip(((lon - WEST) / CELL).astype(int), 0, SHAPE[1] - 1)
    at = row * SHAPE[1] + col
    many = np.bincount(at, minlength=np.prod(SHAPE))
    total = np.bincount(at, values, minlength=np.prod(SHAPE))
    return pack(np.where(many, total / np.maximum(many, 1), -0.01), scale=100)


def shown_pass():
    """The looks of the pass of the maps: place, temperatures and water vapour."""
    with np.load(HERE / "data/track.npz") as d:
        good = d["shown_good"]
        return {k: d[f"shown_{k}"][good] for k in ("lat", "lon", "heat", "water")}


def link():
    said = json.loads((HERE / "fits/link.json").read_text())
    d, looks = shown_pass(), said["looks"]
    short = lambda v: np.round(v, 4).tolist()
    return dict(
        shape=SHAPE,
        maps={
            "3": on_map(d["heat"][:, 2] / 100, d["lat"], d["lon"]),
            "water": on_map(d["water"], d["lat"], d["lon"]),
        },
        looks=dict(
            angle=pack(looks["angle"], scale=1e4),
            water=pack(looks["water"], scale=100),
            heat={k: pack(v, scale=100, zero=100) for k, v in looks["heat"].items()},
        ),
        values={
            k: {n: short(q) for n, q in v.items()} for k, v in said["values"].items()
        },
        counts=said["counts"],
        found=said["found"],
    )


def forget():
    said, d = json.loads((HERE / "fits/forget.json").read_text()), shown_pass()
    kept = ("error", "stripes", "mean")
    return dict(
        shape=SHAPE,
        prices=said["prices"],
        looks=dict(
            heat=[pack(v, scale=100, zero=100) for v in said["looks"]["heat"]],
            water=pack(said["looks"]["water"], scale=100),
            angle=pack(said["looks"]["angle"], scale=1e4),
        ),
        truth=on_map(d["water"], d["lat"], d["lon"]),
        maps={
            k: on_map(np.array(v), d["lat"], d["lon"]) for k, v in said["maps"].items()
        },
        test={
            way: {
                k: [np.round(g["test"][way][k], 3).tolist() for g in said["draws"]]
                for k in kept
            }
            for way in said["draws"][0]["test"]
        },
        few={
            name: [np.round(g["error"], 3).tolist() for g in said[name]]
            for name in ("one pass", "six passes")
        },
    )


def steer():
    said, d = json.loads((HERE / "fits/steer.json").read_text()), shown_pass()
    seen = said["shown"]
    return dict(
        shape=SHAPE,
        weights=said["weights"],
        scores={
            case: {
                k: np.round([v, *g["ends"][k]], 3).tolist()
                for k, v in g["mean"].items()
            }
            for case, g in said["scores"].items()
        },
        views={
            weight: dict(
                maps=[
                    # five more, so that the numbers stay above the −1 of an empty cell
                    on_map(np.clip(v, -4, 4) + 5, d["lat"], d["lon"])
                    for v in g["maps"]
                ],
                dots=[pack(v, scale=100) for v in g["dots"]],
            )
            for weight, g in seen["views"].items()
        },
        angle=pack(seen["angle"], scale=1e4),
        water=pack(seen["water"], scale=100),
        looks=dict(
            heat=[pack(v, scale=100, zero=100) for v in said["looks"]["heat"]],
            water=pack(said["looks"]["water"], scale=100),
            angle=pack(said["looks"]["angle"], scale=1e4),
        ),
    )


def train():
    said, d = json.loads((HERE / "fits/train.json").read_text()), shown_pass()
    return dict(
        shape=SHAPE,
        prices=said["prices"],
        every=said["every"],
        estimates=said["estimates"],
        steps={
            k: [np.round(v, 4).tolist() for v in parts]
            for k, parts in said["steps"].items()
        },
        cases={
            k: [{q: round(v, 3) for q, v in g.items()} for g in got]
            for k, got in said["cases"].items()
        },
        maps=[on_map(np.array(v), d["lat"], d["lon"]) for v in said["maps"].values()],
    )


PAGES = {
    "link": (
        link,
        dict(
            views="What the satellite sees, and the water vapour",
            curve="Each channel against the angle",
            tables="Two centred tables and their product",
            tests="How often a test finds the link",
        ),
    ),
    "forget": (
        forget,
        dict(
            maps="Water vapour from four channels, and its error",
            stripes="The mean error at each angle",
            price="What smaller stripes cost",
            single="Learned from one pass only",
        ),
    ),
    "steer": (
        steer,
        dict(
            parts="Two components on the map",
            dots="The same two components, look by look",
            dial="One number: hide the angle, or seek it",
            seek="Seek the water vapour",
        ),
    ),
    "train": (
        train,
        dict(
            maps="How far to the side, guessed from three numbers",
            race="Two losses in one training",
            cost="What hiding costs",
            bias="Small batches see links that aren't there",
        ),
    ),
}

if __name__ == "__main__":
    for name, (data, figures) in PAGES.items():
        write(HERE, name, figures, data(), shared=[HERE / "track.js"])
        # two pages have a figure called `maps`, so each file also gets the name of its page
        for figure in figures:
            file = HERE / "html" / f"{figure}.html"
            file.replace(file.with_name(f"{name}-{figure}.html"))
