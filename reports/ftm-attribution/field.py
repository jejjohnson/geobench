"""The square that the pages look at, and simulated pictures of leaks in it."""

import json

import numpy as np
from air import HERE, HOUR
from scipy.ndimage import map_coordinates
from scipy.stats import norm

from geobench.tutorials.groups import touching_groups
from geobench.tutorials.settings import read_settings


CONFIG = read_settings(__file__)
LEAKS = read_settings(HERE / "make_leaks.py")
MADE = read_settings(HERE / "make_field.py")
CELLS, NOISE = CONFIG["cells"], CONFIG["noise"]
SIDE = MADE["side"] * 1000.0  # m
CELL = SIDE / CELLS  # m
CENTRES = (np.arange(CELLS) + 0.5) * CELL


class Field:
    """The sites of the square, in metres from its south-west corner."""

    def __init__(self):
        f = json.loads((HERE / "data/field.json").read_text())
        self.all = f
        self.sites = np.array(f["sites"]) * 1000
        self.kind = np.array(f["kind"])
        # how likely each site is to leak, from the other sites of its kind
        self.chance = np.array(f["chance"])[self.kind]


def points(size, count):
    """The middles of `count` parts of a cell, from its own middle."""
    return ((np.arange(count) + 0.5) / count - 0.5) * size


def picture(gas, place, turn):
    """The gas of a torn plume in the cells of the square, without noise (north, east).

    Args:
        gas: a plume of `make_leaks.py`, across the wind and along it.
        place: of the leak, east and north   [m].
        turn: where the wind blows to, in radians from the east to the north.
    """
    fine = points(CELL, CONFIG["fine"])
    east = (CENTRES[:, None] + fine).ravel() - place[0]
    north = (CENTRES[:, None] + fine).ravel() - place[1]
    e, n = np.meshgrid(east, north)
    along = (e * np.cos(turn) + n * np.sin(turn)) / LEAKS["cell"]
    across = (-e * np.sin(turn) + n * np.cos(turn)) / LEAKS["cell"]
    row, column = (
        a + s - 0.5 for a, s in zip((across, along), LEAKS["source"], strict=True)
    )
    read = map_coordinates(gas, [row, column], order=1, mode="constant")
    k = CONFIG["fine"]
    return read.reshape(CELLS, k, CELLS, k).mean((1, 3))


def noticed(seen):
    """The cells of a plume that somebody would notice: groups of touching cells above a
    line."""
    rule = CONFIG["seen"]
    return touching_groups(seen > rule["line"] * NOISE, rule["least"])[0] > 0


class Pictures:
    """Leaks of the square, one after the other: who leaks, how much, in which wind,
    what the satellite sees and what the weather model says about the wind."""

    def __init__(self, seed, worlds):
        with np.load(HERE / "fits/leaks.npz") as f:
            self.gas, self.winds = f["gas"], f["wind"]
        self.rng = np.random.default_rng(seed)
        self.worlds = worlds

    def draw(self, place, number, rate=None):
        """A picture of a leak at a place, in one of the worlds, with a plume that
        somebody would notice; or None."""
        rng = self.rng
        world = self.worlds[number % len(self.worlds)]
        rate = rate or np.exp(rng.uniform(*np.log(CONFIG["rates"])))
        turn, off = rng.uniform(0, 2 * np.pi), rng.normal(size=2)
        clean = rate / HOUR * picture(self.gas[world], place, turn)
        seen = clean + NOISE * rng.normal(size=clean.shape)
        if not noticed(seen).any():
            return None
        wind, wrong = float(self.winds[world]), CONFIG["wind"]
        return dict(
            place=np.asarray(place, float),
            rate=float(rate),
            turn=float(turn),
            wind=wind,
            seen=seen,
            clean=clean,
            told_turn=float(turn + np.radians(wrong["turn"]) * off[0]),
            told_wind=float(wind * np.exp(wrong["speed"] * off[1])),
        )


def wrapped(angle):
    """The same angle between −π and π."""
    return (angle + np.pi) % (2 * np.pi) - np.pi


def wind_prior(turns, speeds, told_turn, told_wind, wrong=None):
    """How likely each direction and speed is, given what the weather model says
    (turn, speed)."""
    wrong = wrong or CONFIG["wind"]
    off = np.degrees(wrapped(turns - told_turn))
    a = norm.pdf(off / wrong["turn"])
    b = norm.pdf(np.log(speeds / told_wind) / wrong["speed"])
    weight = a[:, None] * b
    return weight / weight.sum()
