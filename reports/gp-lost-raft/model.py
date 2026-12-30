"""A lost raft: Gaussian processes for the maps, and what they say at a place that is only known as a distribution.

Units: km east and north of the last known place, days, °C.
"""

from pathlib import Path

import numpy as np
from scipy.linalg import cho_factor, cho_solve

from geobench.tutorials.globe import local_map
from geobench.tutorials.kernels import rbf, squared_distances
from geobench.tutorials.settings import read_settings


HERE = Path(__file__).parent
CONFIG = read_settings(__file__)
KM = 111.2  # one degree of latitude


class Maps:
    """The daily maps, and the cells around a place."""

    def __init__(self):
        z = np.load(HERE / "data/maps.npz")
        real = lambda name, scale: np.where(z[name] == -32768, np.nan, z[name] / scale)
        self.current = (
            np.stack([real("u", 1e4), real("v", 1e4)], -1) * 86.4
        )  # km per day
        self.water = real("water", 100.0)[..., None]
        self.axes = dict(
            current=(z["lat"], z["lon"]), water=(z["water_lat"], z["water_lon"])
        )

    def cells(self, what, day, home, centre):
        """Places (N, 2) and values (N, outputs) of the cells within reach of `centre`, one in `every`."""
        (lat, lon), reach, every = (
            self.axes[what],
            CONFIG["reach"][what],
            CONFIG["every"][what],
        )
        east, north = (
            (lon - home[1]) * KM * np.cos(np.radians(home[0])),
            (lat - home[0]) * KM,
        )
        i, j = (
            np.flatnonzero(abs(a - c) < reach)[::every]
            for a, c in ((north, centre[1]), (east, centre[0]))
        )
        values = getattr(self, what)[day][np.ix_(i, j)].reshape(len(i) * len(j), -1)
        x = np.stack(np.meshgrid(east[j], north[i]), -1).reshape(-1, 2)
        good = np.isfinite(values).all(1)
        return x[good], values[good]


class Field:
    """A GP with an RBF kernel around the mean of its readings, one weight vector for each output."""

    def __init__(self, x, y, size, length, noise):
        self.x, self.size, self.length = x, size, length
        self.mean = y.mean(0)
        K = size**2 * rbf(x, x, length)
        self.factor = cho_factor(K + noise**2 * np.eye(len(x)), lower=True)
        self.alpha = cho_solve(self.factor, y - self.mean)
        self.evidence = float(
            -0.5 * np.sum((y - self.mean) * self.alpha)
            - y.shape[1]
            * (np.log(np.diag(self.factor[0])).sum() + 0.5 * len(x) * np.log(2 * np.pi))
        )

    def at(self, new):
        """m(x) (…, outputs) and v(x) at known places."""
        k = self.size**2 * rbf(new, self.x, self.length)
        return self.mean + k @ self.alpha, np.maximum(
            self.size**2 - np.sum(k.T * cho_solve(self.factor, k.T), 0), 0
        )

    def slope(self, place):
        """dm/dx at one place, (outputs, 2)."""
        k = self.size**2 * rbf(place[None], self.x, self.length)[0]
        return (self.alpha * k[:, None]).T @ (self.x - place) / self.length**2

    def under(self, m, S):
        """The exact moments of f(x) for x ~ 𝒩(m, S): mean, covariance of the outputs, and Cov(x, f)."""
        L2, d = self.length**2, self.x - m
        W = np.linalg.inv(S + L2 * np.eye(2))
        # Ψ₁ = σ² |I + S/ℓ²|^(−½) exp(−½ dᵀ (S + ℓ² I)⁻¹ d)
        psi1 = (
            self.size**2
            / np.sqrt(np.linalg.det(np.eye(2) + S / L2))
            * np.exp(-0.5 * np.sum(d @ W * d, 1))
        )
        mean = psi1 @ self.alpha
        across = S @ W @ (d.T @ (psi1[:, None] * self.alpha))
        # Ψ₂ = σ⁴ |I + 2S/ℓ²|^(−½) exp(−‖xₙ − xₘ‖²/4ℓ² − ½ d̄ᵀ (S + ℓ²/2 I)⁻¹ d̄), d̄ the middle of the pair
        V = np.linalg.inv(S + 0.5 * L2 * np.eye(2))
        own = np.sum(d @ V * d, 1)
        middle = 0.25 * (own[:, None] + own + 2 * d @ V @ d.T)
        psi2 = (
            self.size**4
            / np.sqrt(np.linalg.det(np.eye(2) + 2 * S / L2))
            * np.exp(-squared_distances(self.x, self.x) / (4 * L2) - 0.5 * middle)
        )
        map_error = max(
            self.size**2 - np.sum(psi2 * cho_solve(self.factor, np.eye(len(self.x)))), 0
        )
        moved = self.alpha.T @ psi2 @ self.alpha - np.outer(mean, mean)
        return self.mean + mean, moved, map_error, across


def sigma_points(m, S):
    """2D points of weight 1/2D, that have the mean and the covariance (cubature)."""
    root = np.linalg.cholesky(S + 1e-9 * np.eye(len(m))) * np.sqrt(len(m))
    return np.concatenate([m + root.T, m - root.T])


def spread(points):
    """Mean and covariance of equally likely points."""
    m = points.mean(0)
    return m, (points - m).T @ (points - m) / len(points)


class Raft:
    """The state (east, north, and the drift in km per day that the map misses) from step to step.

    x ← x + h (u(x) + w), w ← a w + q, with q ~ 𝒩(0, s² (1 − a²)) and a = ρʰ.
    """

    def __init__(self, memory, missed, steps):
        self.h, self.a = 1 / steps, memory ** (1 / steps)
        self.q = missed**2 * (1 - self.a**2)

    def _join(self, x, w, u):
        return np.concatenate([x + self.h * (u + w), self.a * w], -1)

    def exact(self, field, m, S):
        """Moment matching, with the averages over the RBF in closed form."""
        u, moved, error, across = field.under(m[:2], S[:2, :2])
        # what the current shares with the whole state: Cov(s, u) = S[:, x] S[x, x]⁻¹ Cov(x, u)
        both = S[:, :2] @ np.linalg.solve(S[:2, :2], across)
        A = np.block(
            [[np.eye(2), self.h * np.eye(2)], [np.zeros((2, 2)), self.a * np.eye(2)]]
        )
        B = np.concatenate([self.h * np.eye(2), np.zeros((2, 2))])
        new = (
            A @ S @ A.T
            + A @ both @ B.T
            + B @ both.T @ A.T
            + B @ (moved + error * np.eye(2)) @ B.T
        )
        return self._join(m[:2], m[2:], u), self._noise(new)

    def line(self, field, m, S):
        """The slope of the map at the best guess."""
        u, v = field.at(m[None, :2])
        J = np.block(
            [
                [np.eye(2) + self.h * field.slope(m[:2]), self.h * np.eye(2)],
                [np.zeros((2, 2)), self.a * np.eye(2)],
            ]
        )
        new = J @ S @ J.T
        new[:2, :2] += self.h**2 * v[0] * np.eye(2)
        return self._join(m[:2], m[2:], u[0]), self._noise(new)

    def points(self, field, m, S):
        """Eight places instead of one."""
        s = sigma_points(m, S)
        u, v = field.at(s[:, :2])
        mean, new = spread(self._join(s[:, :2], s[:, 2:], u))
        new[:2, :2] += self.h**2 * v.mean() * np.eye(2)
        return mean, self._noise(new)

    def particles(self, field, s, rng):
        """Every particle is a raft of its own."""
        u, v = field.at(s[:, :2])
        u = u + np.sqrt(v)[:, None] * rng.standard_normal(u.shape)
        s = self._join(s[:, :2], s[:, 2:], u)
        s[:, 2:] += np.sqrt(self.q) * rng.standard_normal(u.shape)
        return s

    def _noise(self, S):
        S = S + np.diag([0, 0, self.q, self.q])
        return 0.5 * (S + S.T)


def tracks():
    """{(buoy, day): (lat, lon, °C)}."""
    z = np.load(HERE / "data/buoys.npz")
    return {
        (n, int(d)): (a, o, w)
        for n, d, a, o, w in zip(
            z["name"].tolist(), z["day"], z["lat"], z["lon"], z["water"], strict=True
        )
    }


def km(place, home):
    return local_map(place[0], place[1], home[:2], KM)
