"""Many days over one place, turned until the wind blows the same way, and averaged: what
is left is the picture of a steady leak, and the gas that it lets go."""

import numpy as np
from orbits import HERE, LEAST, STEPS

from geobench.tutorials.settings import read_settings


CONFIG = read_settings(__file__)
TO_T_H = 3.6  # kg/s in t/h
ALONG, ACROSS = (
    np.arange(a, b + 1e-9, CONFIG["cell"])
    for a, b in (CONFIG["along"], CONFIG["across"])
)


def places():
    """The looks at every place of `data/places.npz`: a list of looks for each, and each
    look with km to the east and north of the place, the ppb over the look's middle, and
    the wind that blows to the east and north   [m/s]."""
    d = np.load(HERE / "data/places.npz")
    ends = np.append(0, d["ends"])
    where = d["place"][ends[:-1]]
    out = [[] for _ in range(len(d["table"]))]
    x, gas = d["x"] / 100.0, d["gas"] / STEPS + LEAST
    wind = np.stack([d["east"], d["north"]], 1) / 1000.0
    for k, place in enumerate(where):
        part = slice(ends[k], ends[k + 1])
        near = np.hypot(*x[part].T) < CONFIG["near"]
        if near.sum() < CONFIG["least"]:
            continue
        blows = wind[part][near].mean(0)
        if np.hypot(*blows) < CONFIG["calm"]:
            continue
        g = gas[part]
        out[place].append(
            dict(x=x[part], gas=g - np.median(g), wind=blows, day=str(d["day"][k]))
        )
    return out


def angle(looks):
    """Where the wind of each look blows to   [rad, from the east]."""
    return np.array([np.arctan2(k["wind"][1], k["wind"][0]) for k in looks])


def turned(looks, way):
    """Each look's readings as cells of a map in which the angle `way` points along: the
    cell, the ppb and the look they belong to."""
    shape = len(ALONG), len(ACROSS)
    cells, gas, of = [], [], []
    for k, (look, a) in enumerate(zip(looks, way, strict=True)):
        c, s = np.cos(a), np.sin(a)
        i = np.rint((look["x"] @ [c, s] - ALONG[0]) / CONFIG["cell"]).astype(int)
        j = np.rint((look["x"] @ [-s, c] - ACROSS[0]) / CONFIG["cell"]).astype(int)
        ok = (i >= 0) & (i < shape[0]) & (j >= 0) & (j < shape[1])
        cells.append(i[ok] * shape[1] + j[ok])
        gas.append(look["gas"][ok])
        of.append(np.full(ok.sum(), k))
    return np.concatenate(cells), np.concatenate(gas), np.concatenate(of)


def average(cells, gas, speed):
    """The map m(x, y) that explains all readings best if a look with the wind U shows
    m / U: the sum of gas / U over the sum of 1 / U²   [ppb m/s]."""
    size = len(ALONG) * len(ACROSS)
    top = np.bincount(cells, gas / speed, size)
    below = np.bincount(cells, 1 / speed**2, size)
    out = np.where(below > 0, top / np.where(below > 0, below, 1), np.nan)
    return out.reshape(len(ALONG), len(ACROSS))


def flow(m):
    """t/h through lines across the wind: the gas in the middle strip over that in the
    strips on both sides, averaged over the lines downwind."""
    c = CONFIG
    middle, side = np.abs(ACROSS) <= c["strip"], np.abs(ACROSS) >= c["side"]
    lines = (c["lines"][0] <= ALONG) & (c["lines"][1] >= ALONG)
    over = np.nanmean(m[:, middle], 1) - np.nanmean(m[:, side], 1)
    width = middle.sum() * c["cell"] * 1000.0
    return float(np.nanmean(over[lines]) * width * c["ppb"] * c["lift"] * TO_T_H)


def rate(looks, rng=None):
    """What the turned average says, and what it says on average if every look gets the
    wind of another one: that is the ground's own pattern, and not a leak."""
    way, speed = angle(looks), np.array([np.hypot(*k["wind"]) for k in looks])
    one = lambda a, u: flow(average(*(lambda c, g, o: (c, g, u[o]))(*turned(looks, a))))
    raw = one(way, speed)
    if rng is None:
        return raw
    swapped = [
        one(way[p], speed)
        for p in (rng.permutation(len(way)) for _ in range(CONFIG["swaps"]))
    ]
    return raw, float(np.mean(swapped)), float(np.std(swapped))


def leak(looks, tons, rng, off=True):
    """The same looks with a leak of `tons` t/h at the place. Its gas goes where the real
    wind blows, which is not quite the wind that we are told."""
    c, out = CONFIG["leak"], []
    for look in looks:
        speed = np.hypot(*look["wind"]) * (
            np.exp(rng.normal(0, c["speed"])) if off else 1
        )
        a = np.arctan2(look["wind"][1], look["wind"][0]) + (
            np.radians(rng.normal(0, c["way"])) if off else 0
        )
        along = look["x"] @ [np.cos(a), np.sin(a)]
        across = look["x"] @ [-np.sin(a), np.cos(a)]
        near = c["pixel"] / 2
        wide = np.sqrt((c["open"] / speed * np.maximum(along, 0)) ** 2 + near**2)
        flow_ = tons / TO_T_H / (speed * CONFIG["lift"])  # kg/m along the wind
        gas = (
            flow_
            / (np.sqrt(2 * np.pi) * wide * 1000)
            * np.exp(-0.5 * (across / wide) ** 2)
        )
        gas = gas * np.clip((along + near) / (2 * near), 0, 1) / CONFIG["ppb"]
        out.append(look | dict(gas=look["gas"] + gas))
    return out
