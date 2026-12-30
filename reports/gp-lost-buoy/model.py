"""Pathwise samples of the height of the sea: random waves plus one weight for each reading.

Places are in km east and north of 157.5° E, 34° S, times in days after the last message, heights in cm.
"""

from pathlib import Path

import numpy as np
import pandas as pd
from scipy.linalg import cho_factor, cho_solve

from geobench.tutorials.kernels import squared_distances
from geobench.tutorials.settings import read_settings


CONFIG = read_settings(__file__)


HERE = Path(__file__).resolve().parent
DAY0 = pd.Timestamp(CONFIG["day0"])
EAST, NORTH = CONFIG["east"], CONFIG["north"]
SATELLITES, TEST = (
    CONFIG["satellites"],
    CONFIG["test"],
)  # Jason-3 is never used but to test
LOST = CONFIG["lost"]
DEGREE, MIDDLE = (
    111.32,
    np.radians(CONFIG["middle"]),
)  # km in a degree of latitude, and the latitude of the flat map
NAMES = ("size", "reach", "memory", "noise")
BLOCK = CONFIG["block"]
STEP = CONFIG["step"]  # days, one step of Runge-Kutta


def flat(lon, lat):
    """km east and north of the middle of the box, (..., 2)."""
    return np.stack(
        [
            DEGREE * np.cos(MIDDLE) * (np.asarray(lon) - 157.5),
            DEGREE * (np.asarray(lat) + 34),
        ],
        axis=-1,
    )


def readings(satellites=SATELLITES, in_a_row=3):
    """Each `in_a_row` readings along a pass become one: satellite, pass, day, place, height."""
    table = pd.read_csv(HERE / "data/heights.csv")
    table = table[table["satellite"].isin(satellites)]
    table["part"] = table.groupby("pass").cumcount() // in_a_row
    groups = table.groupby(["satellite", "pass", "part"], sort=False)
    table = groups.mean()[groups.size() == in_a_row].reset_index()
    table[["east", "north"]] = flat(table["lon"], table["lat"])
    return table


def data(table):
    """X (N, 3), y (N,) and the mean that was taken off."""
    mean = table["height_cm"].mean()
    return (
        table[["east", "north", "day"]].to_numpy(),
        (table["height_cm"] - mean).to_numpy(),
        mean,
    )


def reaches(theta):
    return np.array([theta["reach"], theta["reach"], theta["memory"]])


def squares(A, B, theta):
    """ρ² between places and days A and B, (len(A), len(B))."""
    return squared_distances(A / reaches(theta), B / reaches(theta))


def matern(r2, size):
    """k = σ² (1 + a + a²/3) exp(-a), a = √5 ρ."""
    a = np.sqrt(5 * r2)
    return size**2 * (1 + a + a * a / 3) * np.exp(-a)


def covariance(X, theta):
    """A = K_XX + σ_ε² I."""
    A = matern(squares(X, X, theta), theta["size"])
    A[np.diag_indices(len(X))] += theta["noise"] ** 2
    return A


def factor(X, theta):
    return cho_factor(
        covariance(X, theta), lower=True, overwrite_a=True, check_finite=False
    )


def waves(theta, F, rng):
    """One random sea before the readings: wavenumbers (F, 3), phases (F,), heights (F,)."""
    omega = (
        rng.normal(size=(F, 3))
        * np.sqrt(5 / rng.chisquare(5, size=(F, 1)))
        / reaches(theta)
    )
    return (
        omega,
        rng.uniform(0, 2 * np.pi, F),
        theta["size"] * np.sqrt(2 / F) * rng.normal(size=F),
    )


def height(sea, X):
    omega, phase, w = sea
    return np.cos((X @ omega.T + phase).astype(np.float32)) @ w


def to_current(slope, north):
    """The geostrophic current, km a day on the flat map, from the slopes east and north in cm per km."""
    latitude = np.radians(-34 + north / DEGREE)
    coriolis = 2 * 7.2921e-5 * np.sin(latitude)
    # the last ratio: a km on the flat map against a km on the globe
    speed = 86.4 * 9.81 / coriolis * 1e-5 * np.cos(MIDDLE) / np.cos(latitude)
    return speed[..., None] * np.stack([-slope[..., 1], slope[..., 0]], axis=-1)


class Seas:
    """Many possible seas, each a function: waves (S, F, ...) and weights (S, N). Without waves, the best map."""

    def __init__(self, theta, X, weights, seas=None):
        self.X = (X / reaches(theta)).T.astype(np.float32)
        self.V = (theta["size"] ** 2 * 5 / 3 * weights / theta["reach"]).astype(
            np.float32
        )
        self.reaches, self.seas = reaches(theta).astype(np.float32), seas

    def current(self, places, day, draws):
        """The current of draw s at place s, (len(draws), 2)."""
        x = (
            np.column_stack([places, np.full(len(places), day)]).astype(np.float32)
            / self.reaches
        )
        slope = np.zeros((len(places), 2))
        for part in range(0, self.X.shape[1], BLOCK):  # small blocks stay in the cache
            east, north, time = (
                x[:, i, None] - self.X[i, part : part + BLOCK] for i in range(3)
            )
            a = np.sqrt(5 * (east * east + north * north + time * time))
            a = (
                -(1 + a) * np.exp(-a) * self.V[draws, part : part + BLOCK]
            )  # ∇k = -σ² (5/3) (1 + a) exp(-a) (x - x') / ℓ²
            slope += np.column_stack(
                [np.einsum("sn,sn->s", a, east), np.einsum("sn,sn->s", a, north)]
            )
        if self.seas is not None:
            omega, phase, w = (part[draws] for part in self.seas)
            angle = (
                omega[..., 0] * places[:, :1]
                + omega[..., 1] * places[:, 1:]
                + omega[..., 2] * day
                + phase
            )
            slope += np.einsum("sf,sfk->sk", -w * np.sin(angle), omega[..., :2])
        return to_current(slope, places[:, 1])

    def drift(self, start, days, draws, rest=None):
        """Runge-Kutta 4 from one start, the places every STEP days, (len(draws), steps + 1, 2).

        `rest` is one more current for each draw, every half step: (2 steps + 1, len(draws), 2).
        """
        p = np.tile(np.asarray(start, float), (len(draws), 1))
        rest = np.zeros((2 * round(days / STEP) + 1, 1, 2)) if rest is None else rest
        out = [p]
        for j in range(round(days / STEP)):
            t, (begin, half, end) = STEP * j, rest[2 * j : 2 * j + 3]
            k1 = self.current(p, t, draws) + begin
            k2 = self.current(p + STEP / 2 * k1, t + STEP / 2, draws) + half
            k3 = self.current(p + STEP / 2 * k2, t + STEP / 2, draws) + half
            k4 = self.current(p + STEP * k3, t + STEP, draws) + end
            p = p + STEP / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
            out.append(p)
        return np.stack(out, axis=1)


def draw(X, y, theta, solve, S, F, seed):
    """S possible seas: new waves for each, and the weights of y - y₀. `solve` multiplies by A⁻¹, (N, S) -> (N, S)."""
    rngs = [np.random.default_rng([seed, s]) for s in range(S)]
    seas = [waves(theta, F, rng) for rng in rngs]
    miss = np.stack(
        [
            y - height(sea, X) - theta["noise"] * rng.normal(size=len(y))
            for sea, rng in zip(seas, rngs, strict=True)
        ],
        axis=1,
    )
    return Seas(
        theta,
        X,
        solve(miss).T,
        tuple(np.stack(part) for part in zip(*seas, strict=True)),
    )


def forgetful(size, memory, days, S, rng):
    """S random currents that forget: the covariance size² exp(-|t - t'| / memory), every half step, (steps, S, 2)."""
    steps, keep = 2 * round(days / STEP) + 1, np.exp(-STEP / 2 / memory)
    out = size * rng.normal(size=(steps, S, 2))
    for j in range(1, steps):
        out[j] = keep * out[j - 1] + np.sqrt(1 - keep**2) * out[j]
    return out


def by_factor(L):
    return lambda b: cho_solve(L, b, check_finite=False)
