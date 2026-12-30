"""Height, current and temperature as one Gaussian: the readings, the covariances and the two steps.

A reading is a row that says how it looks at the height map: its value there, its slope to the east and
its slope to the north. So a height reads the value, and the current of a buoy reads the two slopes.

The 2,378 heights are conditioned on once (`given_heights`). What is left are the 116 days of the buoys,
three readings each, so every model that ties them to the height is fitted in seconds.
"""

import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.linalg import cho_solve, cholesky, solve_triangular
from scipy.optimize import minimize

from geobench.tutorials.globe import local_map
from geobench.tutorials.kernels import matern
from geobench.tutorials.settings import read_settings


CONFIG = read_settings(__file__)


HERE = Path(__file__).resolve().parent
LON0, LAT0, DEGREE = (
    CONFIG["lon0"],
    CONFIG["lat0"],
    np.pi * 6371.0 / 180,
)  # the middle of the box; km in a degree
NOON = CONFIG["noon"]  # the day of the map: noon of 10 February
LEVEL_CM, LEVEL_C = (
    CONFIG["level_cm"],
    CONFIG["level_c"],
)  # how well we know the two averages beforehand
ALIKE_KM = CONFIG["alike_km"]  # buoys that come closer than this travel together

# The settings of the buoys' part, and how far (in factors of e) we expect them from these values:
#   ratio (°C per cm), and the size (°C), width (km) and memory (days) of the temperature's own map
#   the size (m/s), width (km) and memory (days) of what a buoy feels besides the slope
#   the noise of a current (m/s) and of a temperature (°C)
#   the size (°C) and width (cm) of the curve from height to temperature
NAMES = (
    "ratio",
    "own",
    "own_wide",
    "own_days",
    "stray",
    "stray_wide",
    "stray_days",
    "noise_current",
    "noise_warmth",
    "curve",
    "curve_wide",
)
START = np.log(CONFIG["start"])
SPREAD = np.array(CONFIG["spread"])


def to_km(lon, lat):
    return local_map(lat, lon, (LAT0, LON0), DEGREE)


def speed_of_slope(lat):
    """g / f: the speed (m/s) that a slope of 1 cm per km holds up."""
    return 9.81e-5 / (2 * 7.2921e-5 * np.sin(np.radians(lat)))


def readings():
    """The two tables. A `group` holds the buoys that travel together."""
    heights, buoys = (
        pd.read_csv(HERE / "data/heights.csv"),
        pd.read_csv(HERE / "data/buoys.csv"),
    )
    at, day, who = (
        to_km(buoys["lon"].to_numpy(), buoys["lat"].to_numpy()),
        buoys["day"].to_numpy().astype(int),
        buoys["buoy"].to_numpy(),
    )
    group = {name: k for k, name in enumerate(buoys["buoy"].unique())}
    for i in range(len(buoys)):
        for j in np.flatnonzero(
            (day == day[i]) & (np.hypot(*(at - at[i]).T) < ALIKE_KM)
        ):
            old, new = group[who[j]], group[who[i]]
            group = {name: new if k == old else k for name, k in group.items()}
    order = {k: n for n, k in enumerate(dict.fromkeys(group.values()))}
    buoys["group"] = [order[group[name]] for name in who]
    return heights, buoys


def rows(lon, lat, day, kind):
    """`look`: how much of the value, the slope east and the slope north a reading of this kind sees."""
    lon, lat = np.asarray(lon, float), np.asarray(lat, float)
    look = np.zeros((len(lat), 3))
    if kind == "height":
        look[:, 0] = 1
    elif kind == "east":  # u = −(g/f) ∂η/∂y
        look[:, 2] = -speed_of_slope(lat)
    elif (
        kind == "north"
    ):  # v = (g/f) ∂η/∂x, and a degree east is shorter in the north than on our map
        look[:, 1] = (
            speed_of_slope(lat) * np.cos(np.radians(LAT0)) / np.cos(np.radians(lat))
        )
    return dict(
        at=to_km(lon, lat),
        day=np.broadcast_to(np.asarray(day, float), lat.shape).copy(),
        look=look,
    )


def stack(*parts):
    return {key: np.concatenate([part[key] for part in parts]) for key in parts[0]}


def apart(a, b):
    return np.sqrt(((a[:, None] - b[None]) ** 2).sum(-1))


def memory(a, b, days):
    return np.exp(-0.5 * ((a[:, None] - b[None]) / days) ** 2)


def sea_covariance(a, b, sea):
    """Cov of what the rows `a` and `b` see of the height. `sea`: size (cm), width (km), memory (days)."""
    size, wide, days = sea[:3]
    d = a["at"][:, None] - b["at"][None]
    s = np.sqrt(5) * np.sqrt((d**2).sum(-1)) / wide
    fall = np.exp(-s)
    first = 5 / (3 * wide**2) * (1 + s) * fall  # −k′(r)/r
    second = 25 / (3 * wide**4) * fall
    p, q = a["look"], b["look"]
    along_a, along_b = (
        np.einsum("ijk,ik->ij", d, p[:, 1:]),
        np.einsum("ijk,jk->ij", d, q[:, 1:]),
    )
    total = (1 + s + s * s / 3) * fall * np.outer(p[:, 0], q[:, 0])
    total += (
        first * (p[:, :1] * along_b - along_a * q[:, 0] + p[:, 1:] @ q[:, 1:].T)
        - second * along_a * along_b
    )
    return size**2 * memory(a["day"], b["day"], days) * total + LEVEL_CM**2 * np.outer(
        p[:, 0], q[:, 0]
    )


def sea_variance(part, sea):
    """The diagonal of `sea_covariance(part, part)`."""
    size, wide = sea[:2]
    return (
        size**2
        * (
            part["look"][:, 0] ** 2
            + 5 / (3 * wide**2) * (part["look"][:, 1:] ** 2).sum(1)
        )
        + LEVEL_CM**2 * part["look"][:, 0] ** 2
    )


def fit_sea(part, y, start=(30.0, 115.0, 4.5, 2.0)):
    """Size, width, memory and noise of the height with the highest score, from the heights alone."""

    def loss(u):
        sea = np.array(start) * np.exp(u)
        K = sea_covariance(part, part, sea)
        L = cholesky(K + sea[3] ** 2 * np.eye(len(y)), lower=True, check_finite=False)
        alpha = cho_solve((L, True), y, check_finite=False)
        inner = np.outer(alpha, alpha) - cho_solve(
            (L, True), np.eye(len(y)), check_finite=False
        )
        slope = [np.trace(inner) * sea[3] ** 2]
        for k in (2, 1, 0):
            up = sea.copy()
            up[k] *= np.exp(1e-5)
            slope.insert(
                0, 0.5 * np.vdot(inner, sea_covariance(part, part, up) - K) / 1e-5
            )
        return -(
            -0.5 * y @ alpha
            - np.log(np.diag(L)).sum()
            - 0.5 * len(y) * np.log(2 * np.pi)
        ), -np.array(slope)

    found = minimize(
        loss,
        np.zeros(4),
        jac=True,
        method="L-BFGS-B",
        options=dict(maxiter=30, ftol=1e-8),
    )
    return np.array(start) * np.exp(found.x), -found.fun


def given_heights(part, y, new, sea, some):
    """After the heights: the mean of the rows `new`, their covariance with the rows `some` of them, and their variance."""
    L = cholesky(
        sea_covariance(part, part, sea) + sea[3] ** 2 * np.eye(len(y)),
        lower=True,
        check_finite=False,
    )
    W = solve_triangular(
        L, sea_covariance(part, new, sea), lower=True, check_finite=False
    )
    few = {key: value[some] for key, value in new.items()}
    return (
        W.T @ solve_triangular(L, y, lower=True),
        sea_covariance(new, few, sea) - W.T @ W[:, some],
        sea_variance(new, sea) - (W**2).sum(0),
    )


# ---- the buoys, given the heights


def own_maps(kind_a, kind_b, r, a_day, b_day, t):
    """What the temperature and the two parts of the current do not share with the height."""
    same = kind_a[:, None] == kind_b[None]
    warm = same & (kind_a == "warmth")[:, None]
    flow = same & ~warm & (kind_a != "height")[:, None]
    K = warm * (
        LEVEL_C**2
        + t["own"] ** 2
        * matern(r, t["own_wide"], 2.5)
        * memory(a_day, b_day, t["own_days"])
    )
    return K + flow * t["stray"] ** 2 * matern(r, t["stray_wide"], 2.5) * memory(
        a_day, b_day, t["stray_days"]
    )


class Buoys:
    """The rows of the buoys and of a map after the heights, for any choice of ties.

    `ties = (warmth, current)`: whether the temperature is a multiple of the height, and whether the
    current is its slope. `use` marks the readings that a model may see.
    """

    def __init__(self, mean, cov, var, kind, at, day, y):
        self.mean, self.cov, self.var, self.kind, self.at, self.day, self.y = (
            mean,
            cov,
            var,
            kind,
            at,
            day,
            y,
        )
        self.r = apart(at, at[: len(y)])

    def weights(self, t, ties):
        """How much of its row each reading takes from the height."""
        return np.where(
            self.kind == "warmth",
            t["ratio"] * ties[0],
            np.where(self.kind == "height", 1.0, 1.0 * ties[1]),
        )

    def parts(self, p, ties, use, some=slice(None)):
        """`some`: the rows to work out; a fit needs only the readings, a map needs them all."""
        t = dict(zip(NAMES, np.exp(p), strict=True))
        n, w = len(self.y), self.weights(t, ties)
        cross = self.cov[some][:, use] * np.outer(w[some], w[:n][use])
        cross += own_maps(
            self.kind[some],
            self.kind[:n][use],
            self.r[some][:, use],
            self.day[some],
            self.day[:n][use],
            t,
        )
        noise = np.where(
            self.kind[:n] == "warmth", t["noise_warmth"], t["noise_current"]
        )
        return t, w, cross, noise

    def loss(self, p, ties, use):
        t, w, cross, noise = self.parts(p, ties, use, np.flatnonzero(use))
        A = cross + np.diag(noise[use] ** 2)
        L = cholesky(A, lower=True, check_finite=False)
        z = solve_triangular(
            L,
            self.y[use] - (w * self.mean)[: len(self.y)][use],
            lower=True,
            check_finite=False,
        )
        score = (
            -0.5 * z @ z - np.log(np.diag(L)).sum() - 0.5 * len(z) * np.log(2 * np.pi)
        )
        return -score + 0.5 * np.sum(((p - START) / SPREAD) ** 2), score

    def fit(self, ties, use, start=START, fixed=()):
        free = np.array([name not in ("curve", "curve_wide", *fixed) for name in NAMES])

        def loss(u):
            p = start.copy()
            p[free] = u
            return self.loss(p, ties, use)[0]

        found = minimize(loss, start[free], method="L-BFGS-B", options=dict(maxiter=60))
        p = start.copy()
        p[free] = found.x
        return p, self.loss(p, ties, use)[1]

    def predict(self, p, ties, use, some=slice(None)):
        """Mean and variance of the rows `some`, and the noise a new reading would have."""
        n = len(self.y)
        t, w, cross, noise = self.parts(p, ties, use, some)
        A = self.parts(p, ties, use, np.flatnonzero(use))[2] + np.diag(noise[use] ** 2)
        gain = np.linalg.solve(A, cross.T)
        kind, share = self.kind[some], w[some]
        own = np.where(
            kind == "warmth",
            LEVEL_C**2 + t["own"] ** 2,
            np.where(kind == "height", 0.0, t["stray"] ** 2),
        )
        mean = share * self.mean[some] + gain.T @ (
            self.y[use] - (w * self.mean)[:n][use]
        )
        return (
            mean,
            share**2 * self.var[some] + own - np.einsum("ij,ji->i", cross, gain),
            noise,
        )


def tuned():
    """The settings of the height, saved by `fit.py`."""
    return np.array(
        json.loads((HERE / "fits/sea.json").read_text(encoding="utf-8"))["settings"]
    )
