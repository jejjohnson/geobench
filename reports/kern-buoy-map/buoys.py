"""The sea temperature between the drifting buoys of one hour: an average of the neighbours, a line through them, or a solve. Distances are in km."""

from pathlib import Path

import numpy as np
from geobench.tutorials.settings import read_settings
from geobench.tutorials.globe import on_globe as to_points
from geobench.tutorials.kernels import solve_ridge, squared_distances


HERE = Path(__file__).parent


CONFIG = read_settings(__file__)


RADIUS = CONFIG["radius"]  # of the Earth


def hours():
    """The good buoys at 15 UTC on the 15th of each month of 2021: a list with places and temperatures."""
    with np.load(HERE.parent / "kern-split-window/data/pairs.npz") as d:
        q = (d["flag"] == 5) & (d["error"] < 0.3)
        time, lat, lon, sea = (d[k][q] for k in ("time", "lat", "lon", "sea"))
    return [
        dict(places=np.c_[lat, lon][time == t], y=sea[time == t])
        for t in np.unique(time)
        if round(t / 3600) % 24 == 15
    ]


def on_globe(places):
    """The point in space, from latitude and longitude."""
    return to_points(*places.T, RADIUS)


def squares(a, b):
    """Squared distances straight through the Earth, km²."""
    return squared_distances(on_globe(a), on_globe(b))


def kernel(D, h, shape="bell"):
    """The RBF, or the Matérn kernel with a kink at zero (1/2), from squared distances."""
    return np.exp(-0.5 * D / h**2) if shape == "bell" else np.exp(-np.sqrt(D) / h)


def shares(D, h, shape="bell"):
    """The share of each buoy in the average at each new place: the kernel, divided by its sum over the buoys."""
    near = D.min(
        1, keepdims=True
    )  # counted from the nearest one, so a lonely place does not divide zero by zero
    w = (
        np.exp(-0.5 * (D - near) / h**2)
        if shape == "bell"
        else np.exp((np.sqrt(near) - np.sqrt(D)) / h)
    )
    return w / w.sum(1, keepdims=True)


def average(old, y, new, h, shape="bell"):
    return shares(squares(new, old), h, shape) @ y


def along_surface(old, y, new, h):
    """The average, with distances along the surface of the Earth. With the RBF this is not a valid kernel (tutorial 3.1), but an average doesn't care."""
    return (
        shares(
            (2 * RADIUS * np.arcsin(np.sqrt(squares(new, old)) / (2 * RADIUS))) ** 2, h
        )
        @ y
    )


def fair(old, y, new, h, shape="bell"):
    """The average, but each buoy counts less if it has close neighbours."""
    w = shares(squares(new, old), h, shape) / kernel(squares(old, old), h, shape).sum(1)
    return w @ y / w.sum(1)


def east_north(old, place):
    """How far the buoys are to the east and to the north of a place, on the plane that touches the Earth there."""
    P, (lat, lon) = on_globe(old), np.radians(place)
    return np.c_[
        P @ [-np.sin(lon), np.cos(lon), 0],
        P @ [-np.sin(lat) * np.cos(lon), -np.sin(lat) * np.sin(lon), np.cos(lat)],
    ]


def local_line(old, y, new, h, shape="bell", small=0.01):
    """A plane through the neighbours, with the same shares as the average, and its value at the place. `small` keeps the slopes from running away."""
    W, out = shares(squares(new, old), h, shape), np.empty(len(new))
    for i, w in enumerate(W):
        A = np.c_[np.ones(len(old)), east_north(old, new[i]) / h]
        out[i] = np.linalg.solve(
            A.T * w @ A + np.diag([0, small, small]), A.T @ (w * y)
        )[0]
    return out


def solve(old, y, new, h, c, shape="bell"):
    """Kernel ridge regression, as in tutorial 5.1."""
    m = y.mean()
    return m + kernel(squares(new, old), h, shape) @ solve_ridge(
        kernel(squares(old, old), h, shape), y - m, c
    )


def nearest(old, y, new, *_):
    return y[squares(new, old).argmin(1)]


def folds(n, many=5):
    return np.random.default_rng(CONFIG["seed"]).permutation(n) % many


def left_out(hour, way, *setting):
    """Each fifth of the buoys from the others."""
    P, y, group = hour["places"], hour["y"], folds(len(hour["y"]))
    out = np.empty(len(y))
    for g in range(5):
        out[group == g] = way(P[group != g], y[group != g], P[group == g], *setting)
    return out - y
