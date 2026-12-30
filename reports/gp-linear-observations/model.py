"""Pixels, the edge of the ice and slopes as linear readings of one temperature.

The sea is a Matérn-5/2 Gaussian process with an unknown constant mean. A pixel is its average over a round
Gaussian footprint. Because the kernel and the footprint are both round, the covariance of a pixel with a
point, and that of two pixels, depend on their distance alone. So each is worked out once, for a row of
distances, and read off a spline after that (`Blurred`).
"""

from pathlib import Path

import numpy as np
import pandas as pd
from scipy.interpolate import CubicSpline
from scipy.linalg import cholesky, solve_triangular
from scipy.optimize import minimize
from scipy.spatial import cKDTree

from geobench.tutorials.globe import equal_area_map
from geobench.tutorials.kernels import matern
from geobench.tutorials.settings import read_settings


CONFIG = read_settings(__file__)


HERE = Path(__file__).resolve().parent
EARTH_KM, LON0, LAT0 = CONFIG["earth_km"], CONFIG["lon0"], CONFIG["lat0"]
BOX = CONFIG["box"]  # where the maps are: west, east, south, north
FOOTPRINT_KM = CONFIG[
    "footprint_km"
]  # full width at half strength: AMSR2's 35 x 62 km at 6.9 GHz, as a round one
BEAM = FOOTPRINT_KM / (2 * np.sqrt(2 * np.log(2)))  # b, km
FREEZING, EDGE_SD = (
    CONFIG["freezing"],
    CONFIG["edge_sd"],
)  # °C: the water at the ice, and how well its salt lets us know it
EDGE_EVERY = CONFIG["edge_every"]  # every third point of the line: one every 60 km
EDGE_REACH = CONFIG["edge_reach"]  # km: the edge counts where a pixel is this close
ICE_CELL = CONFIG["ice_cell"]  # km: half of a cell of the ice map
NEAR_PIXEL, NEAR_ICE = CONFIG["near_pixel"], CONFIG["near_ice"]  # km


def to_km(lon, lat):
    """Lambert's equal-area map around the middle of the box, km east and north."""
    return equal_area_map(lat, lon, (LAT0, LON0), EARTH_KM)


def to_lonlat(at):
    x, y = at[..., 0], at[..., 1]
    r = np.maximum(np.hypot(x, y), 1e-9)
    c, p0 = 2 * np.arcsin(r / (2 * EARTH_KM)), np.radians(LAT0)
    lat = np.arcsin(np.cos(c) * np.sin(p0) + y * np.sin(c) * np.cos(p0) / r)
    lon = np.arctan2(
        x * np.sin(c), r * np.cos(p0) * np.cos(c) - y * np.sin(p0) * np.sin(c)
    )
    return np.stack([LON0 + np.degrees(lon), np.degrees(lat)], -1)


def apart(a, b):
    return np.sqrt(np.maximum(((a[:, None] - b[None]) ** 2).sum(-1), 0))


def nodes(beam, per_side):
    """Places and weights that average over a round Gaussian footprint."""
    x, w = np.polynomial.hermite_e.hermegauss(per_side)
    return beam * np.stack(np.meshgrid(x, x, indexing="ij"), -1).reshape(
        -1, 2
    ), np.outer(w, w).ravel() / w.sum() ** 2


class Blurred:
    """The correlation of a pixel with a point (`one`) and with another pixel (`two`), by distance.

    A pixel against a pixel is one blur of width √2 b, since the squared widths of the footprints add.
    """

    def __init__(self, wide, beam=BEAM, per_side=11):
        d = np.r_[np.linspace(0, 400, 161), np.geomspace(410, 3000, 60)]
        at, w = nodes(1.0, per_side)

        def blur(b):
            return CubicSpline(
                d,
                matern(np.hypot(d[:, None] - b * at[:, 0], b * at[:, 1]), wide, 2.5)
                @ w,
            )

        self.one, self.two = blur(beam), blur(np.sqrt(2) * beam)


# ---- the readings of one day


def tables():
    return {
        name: pd.read_csv(HERE / f"data/{name}.csv.gz")
        for name in ("pixels", "infrared", "ice", "edge")
    }


class Day:
    """What one day has: pixels `x, y`, the edge, and the hidden infrared `s, t` outside of the ice."""

    def __init__(self, all_tables, day, box=BOX):
        west, east, south, north = box
        part = {name: table[table["day"] == day] for name, table in all_tables.items()}
        inside = {
            name: part[name][
                part[name]["lon"].between(west, east)
                & part[name]["lat"].between(south, north)
            ]
            for name in ("pixels", "infrared")
        }
        self.day = day
        self.x, self.y = (
            to_km(inside["pixels"]["lon"], inside["pixels"]["lat"]),
            inside["pixels"]["temp_c"].to_numpy(),
        )
        self.s, self.t = (
            to_km(inside["infrared"]["lon"], inside["infrared"]["lat"]),
            inside["infrared"]["temp_c"].to_numpy(),
        )
        self.ice = to_km(
            *part["ice"].loc[part["ice"]["kind"] == "ice", ["lon", "lat"]].to_numpy().T
        )
        self.land = to_km(
            *part["ice"].loc[part["ice"]["kind"] == "land", ["lon", "lat"]].to_numpy().T
        )
        self.line = to_km(
            part["edge"]["lon"].to_numpy(), part["edge"]["lat"].to_numpy()
        )
        self.to_ice, self.to_pixel = (
            np.full(len(self.s), np.inf),
            np.full(len(self.s), np.inf),
        )
        self.edge = np.zeros((0, 2))
        if len(self.s) and len(self.ice):
            wet = cKDTree(self.ice).query(self.s)[0] >= ICE_CELL
            self.s, self.t = self.s[wet], self.t[wet]
        if len(self.s) and len(self.line):
            self.to_ice = cKDTree(self.line).query(self.s)[0]
        if len(self.x):
            self.to_pixel = cKDTree(self.x).query(self.s)[0]
            if len(self.line):
                self.edge = self.line[cKDTree(self.x).query(self.line)[0] < EDGE_REACH][
                    ::EDGE_EVERY
                ]

    def slope_seen(self, reach=12.0):
        """The slope of the infrared at each of its places, °C per km, from a plane through the places within `reach` km."""
        tree, slope = cKDTree(self.s), np.full((len(self.s), 2), np.nan)
        for i, here in enumerate(tree.query_ball_point(self.s, reach)):
            if len(here) >= 5:
                slope[i] = np.linalg.lstsq(
                    np.c_[self.s[here] - self.s[i], np.ones(len(here))],
                    self.t[here],
                    rcond=None,
                )[0][:2]
        return slope


# ---- the model

MODELS = CONFIG["models"]


class Sea:
    """One model of one day.

    `measured`: size (°C) and width (km) of the error that neighbours share, the noise that is left, and the
    error of the edge, all from other days.
    """

    def __init__(self, x, y, edge, name, measured, edge_sd=None):
        self.average, use_edge, self.share, loose = MODELS[name]
        self.x, self.edge, self.shared = x, edge if use_edge else edge[:0], measured[:3]
        self.y = np.r_[y, np.full(len(self.edge), FREEZING)]
        self.edge_sd = edge_sd or (measured[3] if loose else EDGE_SD)
        self.d = apart(x, x), apart(x, self.edge), apart(self.edge, self.edge)

    def corr(self, wide):
        if self.average:
            blurred = Blurred(wide)
            return blurred.one, blurred.two
        return (lambda d: matern(d, wide, 2.5),) * 2

    def solve(self, p):
        """Half-solved readings, the mean by least squares, and the score, at the log settings `p`."""
        size, wide = np.exp(p[:2])
        noise = self.shared[2] if self.share else np.exp(p[2])
        one, two = self.corr(wide)
        xx = size**2 * two(self.d[0])
        if self.share:
            xx = xx + self.shared[0] ** 2 * matern(self.d[0], self.shared[1])
        xe = size**2 * one(self.d[1])
        A = np.block([[xx, xe], [xe.T, size**2 * matern(self.d[2], wide, 2.5)]])
        A[np.diag_indices_from(A)] += np.r_[
            np.full(len(self.x), noise**2 + 1e-5),
            np.full(len(self.edge), self.edge_sd**2),
        ]
        L = cholesky(A, lower=True, check_finite=False)
        half = solve_triangular(
            L, np.c_[self.y, np.ones(len(self.y))], lower=True, check_finite=False
        )
        mean = half[:, 1] @ half[:, 0] / (half[:, 1] @ half[:, 1])
        white = half[:, 0] - mean * half[:, 1]
        score = (
            -0.5 * white @ white
            - np.log(np.diag(L)).sum()
            - 0.5 * len(white) * np.log(2 * np.pi)
        )
        return L, white, half[:, 1], mean, score

    def fit(self):
        start = np.log([2, 90] if self.share else [2, 90, 0.1])

        def loss(p):
            try:
                return -self.solve(p)[-1]
            except np.linalg.LinAlgError:
                return 1e9

        self.p = minimize(
            loss,
            start,
            method="Nelder-Mead",
            options=dict(xatol=0.005, fatol=0.02, maxiter=300),
        ).x
        self.L, self.white, self.ones, self.mean, self.score = self.solve(self.p)
        self.settings = np.exp(self.p)
        return self

    def predict(self, s):
        """Mean and standard deviation of the temperature at the places `s`."""
        size, wide = self.settings[:2]
        cross = (
            size**2
            * np.r_[
                self.corr(wide)[0](apart(self.x, s)),
                matern(apart(self.edge, s), wide, 2.5),
            ]
        )
        W = solve_triangular(self.L, cross, lower=True, check_finite=False)
        unknown_mean = (1 - W.T @ self.ones) ** 2 / (self.ones @ self.ones)
        return self.mean + W.T @ self.white, np.sqrt(
            size**2 - (W**2).sum(0) + unknown_mean
        )

    def slope(self, s):
        """Mean (M, 2) and covariance (M, 2, 2) of the slope at the places `s`, °C per km."""
        size, wide = self.settings[:2]
        one = self.corr(wide)[0]
        Ws = []
        for k in (0, 1):
            parts = []
            for at, f in ((self.x, one), (self.edge, lambda d: matern(d, wide, 2.5))):
                d, step = apart(at, s), 0.5
                fall = (f(d + step) - f(np.abs(d - step))) / (2 * step)
                parts.append(
                    size**2
                    * fall
                    * (s[None, :, k] - at[:, None, k])
                    / np.maximum(d, 1e-9)
                )
            Ws.append(
                solve_triangular(
                    self.L, np.concatenate(parts), lower=True, check_finite=False
                )
            )
        W = np.stack(Ws)  # (2, readings, M)
        pull = np.einsum("knm,n->mk", W, self.ones)
        cov = (
            5 / 3 * size**2 / wide**2 * np.eye(2)
            - np.einsum("knm,lnm->mkl", W, W)
            + pull[:, :, None] * pull[:, None] / (self.ones @ self.ones)
        )
        return np.einsum("knm,n->mk", W, self.white), cov


def length_of_slope(mean, cov, draws=400, seed=CONFIG["seed"]):
    """The average length of the slope over draws from the posterior: a length is not linear."""
    z = np.random.default_rng(seed).standard_normal((draws, len(mean), 2))
    return np.linalg.norm(
        mean
        + np.einsum("mkl,dml->dmk", np.linalg.cholesky(cov + 1e-12 * np.eye(2)), z),
        axis=-1,
    )
