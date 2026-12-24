"""The model behind the figures: readings, lost positions, and one sampler for every unknown.

`fit.py` and `gaps.py` import it. Places are km east and north of 22.5° W, 64° S (an equal-area
projection), days count from 1 August 2023.
"""

from pathlib import Path

import numpy as np
import pandas as pd
from scipy.linalg import cholesky, solve_triangular


HERE = Path(__file__).resolve().parent
RADIUS, CENTRE = 6371.0, (-22.5, -64.0)  # km; degrees
FIXED = (1, 2)  # the flags of a position from a satellite; 8 is an estimate
LONGEST = 400  # days between the two fixes around a profile
DRIFT = dict(
    speed=1.5, wander=47.0, memory=41.0, fix=2.0
)  # km a day, km, days, km: `fit_drift` in fit.py finds the middle two
ROUGHNESS = 400.0  # km: how fast the noise may change from south to north
PRIORS = np.array(
    [[np.log(0.7), 0.5], [np.log(200.0), 0.7], [np.log(0.05), 1.0]]
)  # log of size (°C), width (km), noise (°C)
TREND = (3.0, 0.5)  # °C, and °C per 100 km: prior sd of the level and the slope
NODES = np.linspace(-900, 800, 12)  # km north, where the noise is described


def project(lon, lat):
    turn, lat, lat0 = (
        np.radians(lon - CENTRE[0]),
        np.radians(lat),
        np.radians(CENTRE[1]),
    )
    k = RADIUS * np.sqrt(
        2 / (1 + np.sin(lat0) * np.sin(lat) + np.cos(lat0) * np.cos(lat) * np.cos(turn))
    )
    return np.stack(
        [
            k * np.cos(lat) * np.sin(turn),
            k
            * (np.cos(lat0) * np.sin(lat) - np.sin(lat0) * np.cos(lat) * np.cos(turn)),
        ],
        -1,
    )


def north_of(places):
    """Distance north of 64° S along the meridian, km."""
    far = np.maximum(np.hypot(places[..., 0], places[..., 1]), 1e-9)
    angle, lat0 = 2 * np.arcsin(far / (2 * RADIUS)), np.radians(CENTRE[1])
    return RADIUS * (
        np.arcsin(
            np.cos(angle) * np.sin(lat0)
            + places[..., 1] * np.sin(angle) * np.cos(lat0) / far
        )
        - lat0
    )


def matern(distance, length):
    a = np.sqrt(3) * distance / length
    return (1 + a) * np.exp(-a)


def apart(one, two):
    return np.sqrt(np.maximum(((one[:, None] - two[None]) ** 2).sum(-1), 0))


def load():
    """All profiles of the floats, and the ones of the forty days in the box."""
    floats = (
        pd.read_csv(HERE / "data/floats.csv")
        .dropna(subset=["lon", "lat", "day"])
        .sort_values(["float", "day"], ignore_index=True)
    )
    floats["fixed"] = floats["position_qc"].isin(FIXED)
    floats[["east", "north"]] = project(
        floats["lon"].to_numpy(), floats["lat"].to_numpy()
    )
    now = floats[
        floats["day"].between(0, 40)
        & (floats["lat"] < -57)
        & floats["lon"].between(-55, 10)
    ]
    return floats, now


def drift_covariance(one, two, middle, drift=DRIFT):
    """Of one coordinate of a float at two sets of days: a steady drift and a wander around it."""
    steady = 1000.0**2 + drift["speed"] ** 2 * np.outer(one - middle, two - middle)
    return steady + drift["wander"] ** 2 * matern(
        np.abs(one[:, None] - two[None]), drift["memory"]
    )


def where_was_it(days, fix_days, fix_places, drift=DRIFT):
    """Mean (day, 2) and Cholesky factor (day, day) of a float's place, from its fixes."""
    middle, average = days.mean(), fix_places.mean(0)
    a = drift_covariance(fix_days, fix_days, middle, drift) + drift[
        "fix"
    ] ** 2 * np.eye(len(fix_days))
    cross = drift_covariance(days, fix_days, middle, drift)
    weights = np.linalg.solve(a, cross.T).T
    left = (
        drift_covariance(days, days, middle, drift)
        - weights @ cross.T
        + drift["fix"] ** 2 * np.eye(len(days))
    )
    return average + weights @ (fix_places - average), np.linalg.cholesky(left)


def around(fixes, first, last, count=4):
    """The fixes that matter for the days from `first` to `last`."""
    return pd.concat(
        [
            fixes[fixes["day"] < first].tail(count),
            fixes[fixes["day"].between(first, last)],
            fixes[fixes["day"] > last].head(count),
        ]
    )


def readings():
    """The profiles we map: temperature at 300 m, the place in the file, and what the fixes say about the place."""
    floats, now = load()
    now = now.dropna(subset=["t300"]).copy()
    fixes = {name: rows for name, rows in floats[floats["fixed"]].groupby("float")}
    gap = []
    for row in now.itertuples():
        days = fixes[row.float]["day"] if row.float in fixes else pd.Series(dtype=float)
        gap.append(
            0.0
            if row.fixed
            else days[days > row.day].min() - days[days < row.day].max()
        )
    now["gap"] = gap
    now = now[now["gap"] <= LONGEST].reset_index(drop=True)
    mean, factor = (
        now[["east", "north"]].to_numpy().copy(),
        np.zeros((len(now), len(now))),
    )
    for name, rows in now[~now["fixed"]].groupby("float"):
        i, days = rows.index.to_numpy(), rows["day"].to_numpy()
        near = around(fixes[name], days.min(), days.max())
        mean[i], factor[np.ix_(i, i)] = where_was_it(
            days, near["day"].to_numpy(), near[["east", "north"]].to_numpy()
        )
    return now, mean, factor


class Everything:
    """Log-likelihood of the readings given one white vector `u`, from which every unknown is built.

    `u` holds 3 numbers for the settings, one a node for the noise and two a profile for the places,
    all standard normal before we look at the data. What is not opened stays at its usual value.
    """

    def __init__(self, table, mean, factor, known, trend, settings, places, noise):
        self.y, self.n = table["t300"].to_numpy(), len(table)
        self.file, self.mean, self.factor, self.known = (
            table[["east", "north"]].to_numpy(),
            mean,
            factor,
            np.asarray(known, float),
        )
        self.trend, self.settings, self.places, self.noise = (
            trend,
            settings,
            places,
            noise,
        )
        self.average = self.y.mean()
        self.nodes = np.linalg.cholesky(
            matern(np.abs(NODES[:, None] - NODES[None]), ROUGHNESS)
            + 1e-8 * np.eye(len(NODES))
        )
        self.size = 3 + len(NODES) + 2 * self.n
        lost = [
            rows.index.to_numpy() for _, rows in table[~table["fixed"]].groupby("float")
        ]
        at = 3 + len(NODES)
        self.blocks = ([np.arange(3)] if settings else []) + (
            [np.arange(3, at)] if noise else []
        )
        self.blocks += [np.r_[at + i, at + self.n + i] for i in lost] if places else []

    def unpack(self, u):
        logs = (
            PRIORS[:, 0] + PRIORS[:, 1] * u[:3] if self.settings else np.log(self.known)
        )
        x = (
            self.mean + self.factor @ u[3 + len(NODES) :].reshape(2, -1).T
            if self.places
            else self.file
        )
        return (
            np.exp(logs),
            x,
            self.nodes @ u[3 : 3 + len(NODES)] if self.noise else np.zeros(len(NODES)),
        )

    def basis(self, x):
        return np.stack([np.full(len(x), TREND[0]), north_of(x) / 100 * TREND[1]], 1)

    def factorise(self, u):
        (size, width, noise), x, rough = self.unpack(u)
        a = size**2 * matern(apart(x, x), width)
        a[np.diag_indices(self.n)] += noise**2 * np.exp(
            2 * np.interp(north_of(x), NODES, rough)
        )
        if self.trend:
            b = self.basis(x)
            a += b @ b.T
        low = cholesky(a, lower=True, check_finite=False, overwrite_a=True)
        return (
            low,
            x,
            size,
            width,
            solve_triangular(
                low,
                self.y - (0 if self.trend else self.average),
                lower=True,
                check_finite=False,
            ),
        )

    def __call__(self, u):
        low, *_, z = self.factorise(u)
        return (
            -0.5 * z @ z - np.log(np.diag(low)).sum() - 0.5 * self.n * np.log(2 * np.pi)
        )

    def moving(self, u, block):
        """The function to call while only this block changes."""
        return self if block[0] < 3 + len(NODES) else self.one_float(u, block)

    def one_float(self, u, block):
        """The same log-likelihood, up to a constant, when only the places of one float move.

        p(y) = p(the others) p(this float ∣ the others), and the first factor stays as it is.
        """
        i = block[: len(block) // 2] - 3 - len(NODES)
        others = np.setdiff1d(np.arange(self.n), i)
        (size, width, noise), x, rough = self.unpack(u)
        y = self.y - (0 if self.trend else self.average)

        def spread(places):
            return noise**2 * np.exp(2 * np.interp(north_of(places), NODES, rough))

        def covariance(one, two):
            k = size**2 * matern(apart(one, two), width)
            return k + self.basis(one) @ self.basis(two).T if self.trend else k

        rest, own = x[others], self.factor[np.ix_(i, i)]
        low = cholesky(
            covariance(rest, rest) + np.diag(spread(rest)),
            lower=True,
            check_finite=False,
            overwrite_a=True,
        )
        z = solve_triangular(low, y[others], lower=True, check_finite=False)

        def log_likelihood(u):
            here = self.mean[i] + own @ u[block].reshape(2, -1).T
            v = solve_triangular(
                low, covariance(rest, here), lower=True, check_finite=False
            )
            small = np.linalg.cholesky(
                covariance(here, here) + np.diag(spread(here)) - v.T @ v
            )
            left = np.linalg.solve(small, y[i] - v.T @ z)
            return -0.5 * left @ left - np.log(np.diag(small)).sum()

        return log_likelihood

    def predict(self, u, there):
        """Mean and variance of the temperature at new places, and the trend's slope."""
        low, x, size, width, z = self.factorise(u)
        cross = size**2 * matern(apart(x, there), width)
        before = np.full(len(there), size**2)
        slope = 0.0
        if self.trend:
            b, new = self.basis(x), self.basis(there)
            cross += b @ new.T
            before += np.sum(new**2, 1)
            h = solve_triangular(low, b, lower=True)
            slope = TREND[1] * (h.T @ z)[1], TREND[1] ** 2 * (1 - h[:, 1] @ h[:, 1])
        v = solve_triangular(low, cross, lower=True)
        return (
            v.T @ z + (0 if self.trend else self.average),
            before - np.sum(v * v, 0),
            slope,
        )


def sample(model, u, sweeps, rng):
    """Elliptical slice sampling, one block at a time: yields the state after every sweep.

    Every unknown is standard normal before the data, so a proposal is a point on the ellipse through
    the state and a fresh draw of the prior. A refused angle shrinks the bracket: nothing to tune.
    """
    for _ in range(sweeps):
        for block in model.blocks:
            log_likelihood = model.moving(u, block)
            now = log_likelihood(u)
            here, fresh = u[block], rng.standard_normal(len(block))
            floor = now + np.log(rng.random())
            angle = rng.uniform(0, 2 * np.pi)
            low, high = angle - 2 * np.pi, angle
            while True:
                u = u.copy()
                u[block] = here * np.cos(angle) + fresh * np.sin(angle)
                if log_likelihood(u) > floor:
                    break
                low, high = (angle, high) if angle < 0 else (low, angle)
                angle = rng.uniform(low, high)
        yield u
