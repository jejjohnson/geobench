"""A world map of the sea surface temperature, seen at 300 places, and kernels over distances on the globe. Distances are in 1,000 km."""

from pathlib import Path

import numpy as np

from geobench.tutorials.globe import on_globe as to_points
from geobench.tutorials.kernels import KERNELS
from geobench.tutorials.settings import read_settings


HERE = Path(__file__).parent


CONFIG = read_settings(__file__)


RADIUS = CONFIG["radius"]  # of the Earth, 1,000 km
PLACES = CONFIG["places"]  # that we see
LEARN, TEST = tuple(range(*CONFIG["learn"])), tuple(range(*CONFIG["test"]))


def december(year):
    """Latitude, longitude and how much warmer than normal, for each cell of the sea."""
    with np.load(HERE / "data/december.npz") as d:
        good = np.isfinite(d["warmer"]).all(0)
        lat, lon = np.meshgrid(d["latitude"], d["longitude"], indexing="ij")
        return np.c_[lat[good], lon[good]].astype(float), d["warmer"][
            list(d["year"]).index(year)
        ][good].astype(float)


def area(places):
    """How much of the sea a cell of 2 degrees stands for."""
    w = np.cos(np.deg2rad(places[:, 0]))
    return w / w.sum()


def draw_places(places, year, n=PLACES):
    """n places, spread evenly over the area of the sea, others for each year."""
    return np.random.default_rng(year).choice(
        len(places), n, replace=False, p=area(places)
    )


def on_globe(places):
    """The point in space, from latitude and longitude."""
    return to_points(*places.T, RADIUS)


def chord(a, b):
    """The straight way, through the Earth."""
    return np.sqrt(np.maximum(0, 2 * RADIUS**2 - 2 * on_globe(a) @ on_globe(b).T))


def arc(a, b):
    """The way of a ship, along the surface."""
    return 2 * RADIUS * np.arcsin(np.clip(chord(a, b) / (2 * RADIUS), 0, 1))


def of_distance(name, d, ell):
    """One of the base kernels, from a matrix of distances."""
    return KERNELS[name](d.reshape(-1), np.zeros(1), ell).reshape(d.shape)


WAYS = {"arc": arc, "chord": chord}


def spectrum(k, degrees=40, nodes=4000):
    """The weight of a kernel of the angle on each degree of the spherical harmonics (Schoenberg). A negative one: not a kernel on the globe."""
    c, w = np.polynomial.legendre.leggauss(nodes)
    P = np.polynomial.legendre.legvander(c, degrees)
    return (2 * np.arange(degrees + 1) + 1) / 2 * (P.T @ (w * k(RADIUS * np.arccos(c))))
