"""The published plumes as shapes that can be put into another scene."""

import json

import numpy as np
from grounds import HERE, Ground, look
from hunt import Scene
from scipy.ndimage import gaussian_filter, label
from trials import cropped

from geobench.tutorials.settings import read_settings


CONFIG = read_settings(__file__)


def beside():
    """The published masks and plumes of the desert of chapter 12."""
    with np.load(HERE / "ground/beside.npz") as f:
        return f["mask"], json.loads(str(f["plumes"]))


def pieces(reading, mask, plumes, scene):
    """Each piece of a mask that a shape can be made of: its gas in ppm m, and how many
    kg/h it is per m/s of wind: its mass over its length downwind."""
    names, count = label(mask, np.ones((3, 3)))
    for k in range(1, count + 1):
        own = names == k
        rows, columns = np.nonzero(own)
        near = [
            p
            for p in plumes
            if np.hypot(rows - p["row"], columns - p["column"]).min() < CONFIG["near"]
        ]
        high = max(np.ptp(rows), np.ptp(columns)) + 1
        if len(rows) < CONFIG["least"] or high > CONFIG["most"] or not near:
            continue
        gas = np.where(own, np.maximum(gaussian_filter(reading, CONFIG["blur"]), 0), 0)
        at = near[0]["row"], near[0]["column"]
        long = np.hypot(rows - at[0], columns - at[1]).max() * scene.size
        mass = gas.sum() * scene.unit * scene.size**2  # kg
        yield dict(
            gas=gas[rows.min() : rows.max() + 1, columns.min() : columns.max() + 1],
            per_wind=float(mass / long * 3600),  # kg/h for each m/s
            names=[p["name"] for p in near],
            rate=float(sum(p["rate"] for p in near)),
            wind=float(near[0]["wind"]),
            pixels=int(own.sum()),
        )


def shapes(names):
    """The shapes of some scenes, `desert` for the one of chapter 12."""
    out = []
    for name in names:
        scene = Scene(name) if name == "desert" else Ground(name)
        mask, plumes = beside() if name == "desert" else (scene.mask, scene.plumes)
        pictures, noise = look(scene.ln, scene)
        for one in pieces(pictures[0] * noise, mask, plumes, scene):
            out.append(one | dict(scene=name, unit=scene.unit, size=scene.size))
    return out


def as_shape(some, scene, wind):
    """A source of shapes for `trials.layouts`: a published plume at random, turned over
    and by quarters, as the gas of 1 kg/h in so much wind."""

    def shape(rng):
        one = some[rng.integers(len(some))]
        gas = one["gas"] / (one["per_wind"] * wind)
        # the same mass on pixels of another size
        gas = gas * one["unit"] / scene.unit * one["size"] / scene.size
        gas = np.rot90(gas, rng.integers(4))
        return cropped(gas[:: rng.choice([-1, 1])])

    return shape
