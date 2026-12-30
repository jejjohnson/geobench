"""Sea level in space and time from a sparse precision, solved exactly, one step after the other.

The sea is a Matérn field with smoothness 1 on a lattice (the SPDE form) that forgets with an AR(1) from
step to step, so its precision is Lambda_t ⊗ Lambda_s. Every satellite pass has one offset of its own. The
offsets are taken out first: a pass lies between two steps, so this only touches the blocks of these two
steps, which the factor fills anyway. What is left is block tridiagonal with one block per step.

With one step the same code maps a sea that stands still.
"""

import json
from functools import cached_property
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.linalg import cho_solve, cholesky, solve_triangular
from scipy.optimize import minimize
from scipy.sparse import csr_matrix

from geobench.tutorials.settings import read_settings


CONFIG = read_settings(__file__)


HERE = Path(__file__).resolve().parent
WEST, SOUTH, KM, MIDDLE = (
    CONFIG["west"],
    CONFIG["south"],
    111.2,
    CONFIG["middle"],
)  # the corner of the box, km in a degree, the latitude for the km east
H, NX, NY, MARGIN = (
    CONFIG["h"],
    CONFIG["nx"],
    CONFIG["ny"],
    CONFIG["margin"],
)  # the lattice (km)
STEP, NT = CONFIG["step"], CONFIG["nt"]  # the steps (days)
START = CONFIG["start"]  # km, cm, days, cm, cm


def readings():
    """The readings with km from the corner of the lattice and the anomaly from the mean of all of them, `y` (cm)."""
    table = pd.read_csv(HERE / "data/heights.csv")
    table["x"], table["z"] = to_km(table["lon"], table["lat"])
    table["y"] = table["height_cm"] - table["height_cm"].mean()
    return table


def to_km(lon, lat):
    return (lon - WEST) * KM * np.cos(np.deg2rad(MIDDLE)) + MARGIN, (
        lat - SOUTH
    ) * KM + MARGIN


def nodes(x, z, h=H, nx=NX, ny=NY):
    """The four nodes around every place and their weights: a sparse (N, nx ny) matrix."""
    x, z = np.asarray(x) / h, np.asarray(z) / h
    i, j = np.minimum(x.astype(int), nx - 2), np.minimum(z.astype(int), ny - 2)
    u, v, row = x - i, z - j, np.arange(len(x))
    assert min(i.min(), j.min(), u.min(), v.min()) >= 0
    assert max(u.max(), v.max()) <= 1
    weights = np.concatenate([(1 - u) * (1 - v), (1 - u) * v, u * (1 - v), u * v])
    columns = np.concatenate(
        [i * ny + j, i * ny + j + 1, (i + 1) * ny + j, (i + 1) * ny + j + 1]
    )
    return csr_matrix((weights, (np.tile(row, 4), columns)), shape=(len(x), nx * ny))


def laplacian(n):
    """The second difference on a line, with nothing beyond its ends."""
    return (
        np.diag(np.r_[1.0, np.full(n - 2, 2.0), 1.0]) - np.eye(n, k=1) - np.eye(n, k=-1)
    )


class Tracks:
    """What the readings bring that does not depend on the settings, for steps of `step` days from day `begin`.

    `still=True` ignores the days: one map for all readings.
    """

    def __init__(
        self, table, begin=0.0, step=STEP, nt=NT, still=False, h=H, nx=NX, ny=NY
    ):
        self.nt, self.shape, self.h, self.step, self.n = (
            1 if still else nt,
            (nx, ny),
            h,
            step,
            len(table),
        )
        self.begin, self.still, self.y = begin, still, table["y"].to_numpy()
        place, before, late = (
            nodes(table["x"], table["z"], h, nx, ny),
            *self.when(table["day"]),
        )
        self.parts, ns = [], nx * ny
        for k in range(max(self.nt - 1, 1)):
            here = np.flatnonzero(before == k)
            a, w, y = place[here], late[here][:, None], self.y[here]
            A = (
                a
                if still
                else csr_matrix(
                    np.hstack([(a.multiply(1 - w)).toarray(), a.multiply(w).toarray()])
                )
            )
            code, passes = pd.factorize(table["pass"].to_numpy()[here])
            of = csr_matrix(
                (np.ones(len(here)), (np.arange(len(here)), code)),
                shape=(len(here), len(passes)),
            )
            self.parts.append(
                dict(
                    G=(A.T @ A).toarray(),
                    S=(A.T @ of).toarray(),
                    g=A.T @ y,
                    s=of.T @ y,
                    n=np.bincount(code, minlength=len(passes)).astype(float),
                    passes=passes,
                )
            )
        i, j = laplacian(nx) / h**2, laplacian(ny) / h**2
        self.L = np.kron(i, np.eye(ny)) + np.kron(np.eye(nx), j)
        self.waves = np.add.outer(np.linalg.eigvalsh(i), np.linalg.eigvalsh(j)).ravel()
        self.ns, self.yy = ns, float(self.y @ self.y)

    def when(self, day):
        """The step before every day, and how far the day is from it to the next one."""
        t = (np.asarray(day, float) - self.begin) / self.step
        if self.still:
            return np.zeros(len(t), int), np.zeros(len(t))
        before = np.clip(t.astype(int), 0, self.nt - 2)
        return before, t - before


class Solved:
    """The posterior of the sea and the offsets at one choice of settings."""

    def __init__(self, s, tracks):
        self.s, self.tracks = s, tracks
        nt, ns, noise = tracks.nt, tracks.ns, s["noise"] ** 2
        kappa = np.sqrt(8) / s["range"]
        a = np.eye(ns) * kappa**2 + tracks.L
        front = tracks.h**2 / (4 * np.pi * kappa**2 * s["size"] ** 2)
        Q = front * (a @ a)
        rho = np.exp(-tracks.step / s["memory"]) if nt > 1 else 0.0
        self.rho = rho
        inner = np.full(nt, 1 + rho**2)
        inner[[0, -1]] = 1.0
        D = [Q * c / (1 - rho**2) for c in inner]
        E = [-rho / (1 - rho**2) * Q for _ in range(nt - 1)]  # step k + 1 with step k
        g, energy, logdet_noise = (
            np.zeros((nt, ns)),
            tracks.yy / noise,
            tracks.n * np.log(noise),
        )
        for k, part in enumerate(tracks.parts):
            # taking the offsets out: the noise of a pass is noise I + offset² 1 1ᵀ
            shrink = s["offset"] ** 2 / (noise * (noise + part["n"] * s["offset"] ** 2))
            M = part["G"] / noise - (part["S"] * shrink) @ part["S"].T
            v = part["g"] / noise - part["S"] @ (shrink * part["s"])
            energy -= shrink @ part["s"] ** 2
            logdet_noise += np.log1p(part["n"] * s["offset"] ** 2 / noise).sum()
            if nt == 1:
                D[0] += M
                g[0] += v
                continue
            D[k] += M[:ns, :ns]
            D[k + 1] += M[ns:, ns:]
            E[k] += M[ns:, :ns]
            g[k] += v[:ns]
            g[k + 1] += v[ns:]
        # the block Cholesky factor, forwards: this is a Kalman filter that carries precisions
        self.C, self.B, half = [], [], np.zeros((nt, ns))
        for k in range(nt):
            if k:
                B = solve_triangular(
                    self.C[-1], E[k - 1].T, lower=True, check_finite=False
                ).T
                self.B.append(B)
                D[k] -= B @ B.T
                g[k] -= B @ half[k - 1]
            self.C.append(cholesky(D[k], lower=True, check_finite=False))
            half[k] = solve_triangular(self.C[k], g[k], lower=True, check_finite=False)
        self.half = half
        logdet_post = 2 * sum(np.log(np.diag(C)).sum() for C in self.C)
        logdet_prior = nt * (
            ns * np.log(front) + 2 * np.log(kappa**2 + tracks.waves).sum()
        ) - ns * (nt - 1) * np.log(1 - rho**2)
        self.score = -0.5 * (
            energy
            - (half**2).sum()
            + logdet_post
            - logdet_prior
            + logdet_noise
            + tracks.n * np.log(2 * np.pi)
        )

    @cached_property
    def mean(self):
        """The map of every step, (steps, nodes)."""
        out = np.zeros_like(self.half)
        for k in reversed(range(len(out))):
            v = self.half[k] - (self.B[k].T @ out[k + 1] if k + 1 < len(out) else 0)
            out[k] = solve_triangular(
                self.C[k], v, lower=True, trans="T", check_finite=False
            )
        return out

    @cached_property
    def cov(self):
        """The covariance of every step, and of every step with the one before: the selected inverse, backwards."""
        nt, same, cross = len(self.C), [None] * len(self.C), []
        for k in reversed(range(nt)):
            own = cho_solve(
                (self.C[k], True), np.eye(self.tracks.ns), check_finite=False
            )
            if k + 1 < nt:
                back = solve_triangular(
                    self.C[k], self.B[k].T, lower=True, trans="T", check_finite=False
                )
                cross.append(-same[k + 1] @ back.T)
                own += back @ same[k + 1] @ back.T
            same[k] = own
        return same, cross[::-1]

    def sea(self, x, z, day):
        """Mean and standard deviation of the sea at places and days."""
        t = self.tracks
        a, before, late = nodes(x, z, t.h, *t.shape), *t.when(day)
        quad = lambda rows, S: np.asarray(rows.multiply(rows @ S).sum(axis=1)).ravel()  # noqa: E731
        mean, var = np.empty(len(before)), np.empty(len(before))
        for k in np.unique(before):
            here = np.flatnonzero(before == k)
            rows, w = a[here], late[here]
            mean[here], var[here] = (
                (1 - w) * (rows @ self.mean[k]),
                (1 - w) ** 2 * quad(rows, self.cov[0][k]),
            )
            if t.nt > 1:
                mean[here] += w * (rows @ self.mean[k + 1])
                var[here] += w**2 * quad(rows, self.cov[0][k + 1]) + 2 * w * (
                    1 - w
                ) * quad(rows, self.cov[1][k].T)
        return mean, np.sqrt(var)

    def offsets(self):
        """The offset of every pass (cm), by its number."""
        out, noise = {}, self.s["noise"] ** 2
        for k, part in enumerate(self.tracks.parts):
            sea = (
                self.mean[k]
                if self.tracks.nt == 1
                else np.concatenate([self.mean[k], self.mean[k + 1]])
            )
            left = part["s"] - part["S"].T @ sea
            out |= dict(
                zip(
                    part["passes"].tolist(),
                    left / (part["n"] + noise / max(self.s["offset"], 1e-9) ** 2),
                    strict=True,
                )
            )
        return pd.Series(out).sort_index()


def fit(tracks, fixed=None, start=START):
    """The settings with the highest score, summed over `tracks` when it is a list. `fixed` settings stay as they are."""
    tracks, fixed = tracks if isinstance(tracks, list) else [tracks], fixed or {}
    free = [k for k in start if k not in fixed]

    def loss(v):
        s = {**start, **fixed, **dict(zip(free, np.exp(v).tolist(), strict=True))}
        return -sum(Solved(s, one).score for one in tracks)

    low, high = (
        dict(range=60, size=2, memory=0.3, offset=1e-2, noise=0.3),
        dict(range=3000, size=200, memory=2000, offset=30, noise=30),
    )
    found = minimize(
        loss,
        [np.log(start[k]) for k in free],
        method="L-BFGS-B",
        bounds=[(np.log(low[k]), np.log(high[k])) for k in free],
        options=dict(ftol=1e-9),
    )
    return {
        **start,
        **fixed,
        **dict(zip(free, np.exp(found.x).tolist(), strict=True)),
    }, found


def write(name, content):
    (HERE / "fits").mkdir(exist_ok=True)
    (HERE / "fits" / name).write_text(json.dumps(content, indent=1) + "\n")
