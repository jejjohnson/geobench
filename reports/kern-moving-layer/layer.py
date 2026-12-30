"""PCA and kernel PCA of temperature profiles, with a straight or a curved way back from the components to the profile."""

from pathlib import Path

import numpy as np

from geobench.tutorials.kernels import rbf, solve_ridge, typical_distance
from geobench.tutorials.settings import read_settings


HERE = Path(__file__).parent


CONFIG = read_settings(__file__)
LEARN, CHOOSE = (
    CONFIG["learn"],
    CONFIG["choose"],
)  # we learn from the years before the first, choose the settings on the years between, and test on the rest


def profiles():
    with np.load(HERE / "data/profiles.npz") as d:
        year = (
            d["day"].astype("datetime64[D]").astype("datetime64[Y]").astype(int) + 1970
        )
        return dict(
            X=d["temperature"] / 1000,
            east=d["east"].astype(int),
            day=d["day"].astype(int),
            year=year,
            depth=d["depth"],
        )


def some(d, first, last, many):
    """The rows of up to `many` days of each mooring between two years, evenly spread over its good days."""
    rows = []
    for east in np.unique(d["east"]):
        q = np.flatnonzero(
            (d["east"] == east) & (d["year"] >= first) & (d["year"] < last)
        )
        q = q[np.argsort(d["day"][q])]
        rows.append(
            q[
                np.unique(
                    np.linspace(0, len(q) - 1, min(many, len(q))).round().astype(int)
                )
            ]
        )
    return np.concatenate(rows)


def warm_layer(X, depth):
    """How deep the water is 20 °C or warmer: the first crossing, on straight lines between the depths. Zero if the surface is colder."""
    i, row = (X < 20).argmax(1), np.arange(len(X))
    above, below = X[row, i - 1], X[row, i]
    return np.where(
        i == 0,
        0,
        depth[i - 1]
        + (depth[i] - depth[i - 1]) * (above - 20) / np.where(i == 0, 1, above - below),
    )


def straight(Z, X, new):
    """What we want as a straight line in each component."""
    P = np.c_[np.ones(len(Z)), Z]
    return np.c_[np.ones(len(new)), new] @ np.linalg.lstsq(P, X, rcond=None)[0]


def curved(Z, X, new, ridge, width=1.0):
    """Kernel ridge from the components back to the profile. `width` is the length, in typical distances."""
    length, mean = width * typical_distance(Z), X.mean(0)
    return mean + rbf(new, Z, length) @ solve_ridge(rbf(Z, Z, length), X - mean, ridge)
