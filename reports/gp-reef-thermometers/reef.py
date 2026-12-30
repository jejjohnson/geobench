"""The sea around the Great Barrier Reef: its cells, its warm and cold months, the GP, and the rules that place thermometers."""

from pathlib import Path

import jax
import kernellib as kl
import numpy as np
from scipy.io import netcdf_file
from scipy.linalg import solve

from geobench.tutorials.settings import read_settings


jax.config.update("jax_enable_x64", True)
HERE = Path(__file__).parent
CONFIG = read_settings(__file__)
NOISE = CONFIG["thermometer"]


def load():
    """Cells of the sea (degrees and km), which of them have reefs, and how much warmer than usual each month was [degC]."""
    with netcdf_file(HERE / "data/temperature.nc", mmap=False) as file:
        value, lat, lon, time = (
            np.array(file.variables[k][:], float)
            for k in ("sea_surface_temperature", "latitude", "longitude", "time")
        )
    with np.load(HERE / "data/reefs.npz") as file:
        has = np.zeros(value.shape[1:], bool)
        has[
            np.abs(lat[:, None] - file["lat"]).argmin(0),
            np.abs(lon[:, None] - file["lon"]).argmin(0),
        ] = True
    row, column = np.nonzero(
        (value[0] > -10) & (lat[:, None] <= CONFIG["north"]) & (lon >= CONFIG["west"])
    )
    at, value = np.c_[lat[row], lon[column]], value[:, row, column]
    edge = np.array(CONFIG["park"])
    inside = (at[:, 0] >= edge[-1, 0]) & (
        at[:, 1] <= np.interp(-at[:, 0], -edge[:, 0], edge[:, 1])
    )
    months = time.astype("datetime64[s]").astype("datetime64[M]")
    year, month = months.astype(int) // 12 + 1970, months.astype(int) % 12 + 1
    learned = (year >= CONFIG["learn"][0]) & (year <= CONFIG["learn"][1])
    warmer, kept = [], np.isin(month, CONFIG["months"]) & (year >= CONFIG["learn"][0])
    for t in np.nonzero(kept)[0]:
        warmer.append(value[t] - value[learned & (month == month[t])].mean(0))
    south, east = CONFIG["centre"]
    x = 111.195 * np.c_[at[:, 0] - south, (at[:, 1] - east) * np.cos(np.radians(south))]
    return dict(
        at=at,
        x=x,
        reef=has[row, column] & inside,
        warmer=np.array(warmer),
        month=months[kept],
        learned=learned[kept],
    )


def covariance(s, x, y=None, smoothness=CONFIG["smoothness"]):
    """What all cells share, and a Matérn part. The settings: all, size [degC], length [km]."""
    return s["all"] ** 2 + kl.Matern(
        nu=smoothness, lengthscale=s["length"], variance=s["size"] ** 2
    )(x, x if y is None else y)


# ---- rules: what a thermometer in each cell is worth, from the covariance P that is left after the ones that are there
def doubt(P, chosen, C):
    return np.diag(P).copy()


def rest(P, chosen, C):
    """Mutual information between the thermometers and all cells without one (Krause, Singh and Guestrin 2008)."""
    free = np.setdiff1d(np.arange(len(P)), chosen)
    given = np.ones(len(P))
    given[free] = 1 / np.diag(
        np.linalg.inv(C[np.ix_(free, free)] + NOISE**2 * np.eye(len(free)))
    )
    return (np.diag(P) + NOISE**2) / given


def for_cells(cells):
    """By how much a thermometer lowers the summed variance of some cells."""
    return lambda P, chosen, C: (P[cells] ** 2).sum(0) / (np.diag(P) + NOISE**2)


def greedy(C, count, worth, allowed=None):
    """One thermometer after the other, each where it is worth the most."""
    chosen, P = [], C.copy()
    for _ in range(count):
        w = worth(P, chosen, C)
        w[chosen] = -np.inf
        if allowed is not None:
            w[~allowed] = -np.inf
        i = int(w.argmax())
        chosen.append(i)
        P -= np.outer(P[:, i], P[i]) / (P[i, i] + NOISE**2)
    return chosen


def farthest(x, count):
    """Each one as far as possible from the others, starting in the middle."""
    chosen = [int(((x - x.mean(0)) ** 2).sum(1).argmin())]
    while len(chosen) < count:
        chosen.append(
            int(np.min([((x - x[i]) ** 2).sum(1) for i in chosen], 0).argmax())
        )
    return chosen


def weights(C, chosen):
    """The matrix that makes a map (cells) from the readings (thermometers)."""
    return solve(
        C[np.ix_(chosen, chosen)] + NOISE**2 * np.eye(len(chosen)),
        C[chosen],
        assume_a="pos",
    ).T


def variance(C, chosen):
    return np.diag(C) - (weights(C, chosen) * C[:, chosen]).sum(1)


def information(C, chosen):
    """Nats that the readings of some thermometers give about the field."""
    return (
        0.5
        * np.linalg.slogdet(np.eye(len(chosen)) + C[np.ix_(chosen, chosen)] / NOISE**2)[
            1
        ]
    )
