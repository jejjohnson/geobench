"""Pictures with leaks of ours in them, and what a drawn mask is worth: what the pages of
chapter 17 share."""

import json
import sys
from pathlib import Path

import numpy as np

from geobench.tutorials.settings import read_settings


HERE = Path(__file__).resolve().parent
sys.path.append(str(HERE.parent / "ftm-learned-detectors"))  # chapter 16: the leaks

from grounds import look  # noqa: E402
from hunt import Scene, crossing, line_for, robust, touching_groups  # noqa: E402, F401
from trials import layouts  # noqa: E402


CONFIG = read_settings(__file__)
RATES = np.geomspace(*CONFIG["rates"][:2], CONFIG["rates"][2])


def begin(name):
    """A scene of chapter 12 and its pictures without a leak of ours."""
    scene = Scene(name)
    scene.sees = np.ones(scene.shape, bool)
    return scene, *look(scene.ln, scene)


def build(name):
    """Put leaks of every size into a scene and write its pictures."""
    scene, empty, noise = begin(name)
    out = dict(
        empty=empty.astype("float16"),
        clean=scene.clean,
        noise=noise,
        size=scene.size,
        unit=scene.unit,
        pixel=scene.pixel,
        square=scene.square,
        light=scene.light.mean(-1).astype("float32"),
    )
    for part, count in CONFIG["layouts"].items():
        put = layouts(scene, "ragged", count, CONFIG["seeds"][part])
        shown = [
            [look(scene.ln + scene.darker(r * one.gas), scene) for r in RATES]
            for one in put
        ]
        out |= {
            f"{part}_gas": np.stack([one.gas for one in put]).astype("float32"),
            f"{part}_names": np.stack([one.names for one in put]).astype("int16"),
            f"{part}_noise": np.array([[n for _, n in row] for row in shown]),
            f"{part}_maps": np.stack([[p for p, _ in row] for row in shown]).astype(
                "float16"
            ),
        }
    (HERE / "worlds").mkdir(exist_ok=True)
    np.savez_compressed(HERE / f"worlds/{name}.npz", **out)


class World:
    """A scene with leaks in it. `empty` and every picture are the three maps of
    chapter 16: the filter's map in noises, how strange a pixel is, how bright."""

    def __init__(self, name):
        with np.load(HERE / f"worlds/{name}.npz") as f:
            self.data = {k: f[k] for k in f.files}
        self.name, d = name, self.data
        self.clean, self.noise = d["clean"], float(d["noise"])
        self.size, self.unit = float(d["size"]), float(d["unit"])
        self.square, self.light = float(d["square"]), d["light"]
        self.empty = d["empty"].astype("float32")
        self.shape = self.clean.shape

    def leaks(self, part="test", rates=range(len(RATES))):
        """Each layout at each rate: its index, the rate's, the three maps, the gas in
        noises, and which leak a pixel belongs to."""
        d = self.data
        for i in range(len(d[f"{part}_gas"])):
            for k in rates:
                gas = RATES[k] * d[f"{part}_gas"][i] / d[f"{part}_noise"][i, k]
                maps = d[f"{part}_maps"][i, k].astype("float32")
                yield i, k, maps, gas, d[f"{part}_names"][i]


def pieces(mask, least=CONFIG["touch"]):
    """The groups of enough touching pixels of a mask, numbered from 1."""
    names, _ = touching_groups(mask, least)
    return np.unique(names, return_inverse=True)[1].reshape(mask.shape)


def line_of(draw, empty, clean, lines, falses=CONFIG["falses"]):
    """The lowest of some rising `lines` from which on a method draws at most so many
    pieces in the clean ground. `draw(maps, line)` gives a mask."""
    good = lines[-1]
    for line in lines[::-1]:
        if pieces(draw(empty, line) & clean).max() > falses:
            break
        good = line
    return float(good)


def compare(drawn, maps, gas, names, old=None, least=CONFIG["touch"], labels=None):
    """What a drawn mask is worth, a row for each leak: whether any of it was drawn, the
    overlap with the truth (IoU), the share of the true pixels that was drawn, the pixels
    drawn and true, and the gas that the readings in the drawn pieces add up to, over the
    true gas. `old` are pixels that were drawn without our leaks, and `labels` the number of
    each pixel's piece if they aren't what touches."""
    parts = pieces(drawn, least) if labels is None else labels
    if old is not None:  # a piece that is mostly an old one is not a find
        was = np.bincount(parts.ravel(), (old > 0).ravel())
        leak = np.bincount(parts.ravel(), (names > 0).ravel())
        parts = np.where(((was > 0) & (leak <= was))[parts], 0, parts)
    truth = np.where(gas > CONFIG["seen"], names, 0)
    leaks, count = names.max(), parts.max() + 1
    # how many pixels each leak (row) shares with each piece (column)
    shared = np.bincount(truth.ravel() * count + parts.ravel(), None, count * (leaks + 1))
    shared = shared.reshape(leaks + 1, count)[1:, 1:]
    size = np.bincount(parts.ravel(), None, count)[1:]
    read = np.bincount(parts.ravel(), maps[0].ravel(), count)[1:]
    gas = np.bincount(names.ravel(), gas.ravel(), leaks + 1)[1:]
    true = np.bincount(truth.ravel(), None, leaks + 1)[1:]
    mine, both = shared > 0, shared.sum(1)
    drawn = mine @ size
    return np.stack(
        [
            mine.any(1),
            both / np.maximum(drawn + true - both, 1),
            both / np.maximum(true, 1),
            drawn,
            true,
            mine @ read / gas,
        ],
        1,
    ).astype(float)


WORTH = ("found", "overlap", "caught", "drawn", "true", "mass")


def judge(world, draw, line, part="test", rates=range(len(RATES)), base=None):
    """`compare` for every leak of a part, (rate, leak, 6), for a method at a line."""
    old = draw(world.empty, line) if base is None else base
    old = pieces(old & world.clean)
    out = {k: [] for k in rates}
    for _, k, maps, gas, names in world.leaks(part, rates):
        out[k].append(compare(draw(maps, line) & world.clean, maps, gas, names, old))
    return np.stack([np.concatenate(out[k]) for k in rates])


def summary(rows, rates=RATES):
    """Of `judge`'s rows: by rate, the share that is found, and the medians of the others
    over the leaks that are found; and the leak that is found half of the time."""
    rng = np.random.default_rng(CONFIG["redraws"])
    found = rows[..., 0] > 0
    n = found.shape[1]
    half = crossing(rates, found.mean(1))
    redrawn = [
        crossing(rates, found[:, rng.integers(0, n, n)].mean(1))
        for _ in range(CONFIG["tries"])
    ]
    middle = lambda v: [
        float(np.median(a[f])) if f.sum() > 4 else None
        for a, f in zip(v, found, strict=True)
    ]
    return dict(
        half=half if np.isfinite(half) else None,
        likely=np.quantile(np.nan_to_num(redrawn, nan=rates[-1]), [0.1, 0.9]).tolist(),
        share=found.mean(1).tolist(),
        all=rows[..., 1].mean(1).tolist(),  # the overlap with zeros for the missed
        **{w: middle(rows[..., i]) for i, w in enumerate(WORTH) if i},
    )


def save(name, values):
    """Write `fits/<name>.json`."""
    (HERE / "fits").mkdir(exist_ok=True)
    (HERE / f"fits/{name}.json").write_text(json.dumps(values, allow_nan=False))


if __name__ == "__main__":
    build(sys.argv[1])
