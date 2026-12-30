"""The Gaussian process of the page on a grid with holes, solved through the mask with NumPy.

The table has a row per day and a column per place. Its covariance is K_t x K_s, both exponential, and the readings are
the cells that were seen, with noise. `Sheet` has the product through the mask, the partial Cholesky preconditioner,
conjugate gradients for many right-hand sides at once, the score with its slopes, the best guess and the draws.
"""

import json
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from scipy.linalg import cho_factor, cho_solve, eigh_tridiagonal

from geobench.tutorials.settings import read_settings


CONFIG = read_settings(__file__)


HERE = Path(__file__).parent
NAMES = ("memory", "reach", "size", "noise")  # days, km, log10, log10
# where the search begins. By eye it was 6, 200, 0.24 and 0.08, and a first search from there came close to these, with a noise near zero
GUESS = CONFIG["guess"]
FLOOR = CONFIG[
    "floor"
]  # of the noise. An exponential kernel is so rough that it takes on the noise too, and the search would end at zero
FEWEST = CONFIG["fewest"]  # a place counts as sea when it was seen on this many days


def bay():
    """The table (days, places) with NaN in the holes, the places in km, and which cells of the map they are."""
    with np.load(HERE / "data" / "bay.npz") as file:
        maps, lat, lon = file["log_chl"], file["lat"], file["lon"]
    sea = np.isfinite(maps).sum(0) >= FEWEST
    north, east = np.meshgrid(lat, lon, indexing="ij")
    km = np.stack(
        [
            111.2 * (north[sea] - 45.75),
            111.3 * np.cos(np.deg2rad(45.75)) * (east[sea] + 5.5),
        ],
        1,
    )
    return maps[:, sea], km, sea


def centred(table):
    """The table minus the mean of each place over the days that it was seen, and these means."""
    level = np.nanmean(table, axis=0)
    return table - level, level


def distances(km):
    return np.sqrt(((km[:, None] - km[None]) ** 2).sum(-1))


@dataclass
class Solve:
    """What conjugate gradients found: the solutions, the steps, and the numbers for the determinant."""

    x: np.ndarray
    steps: int
    alphas: np.ndarray
    betas: np.ndarray


class Sheet:
    """Readings on a table with holes, at one choice of the settings."""

    def __init__(self, table, apart, settings, rank=300, days=None):
        self.seen = np.isfinite(table)
        self.cells = np.flatnonzero(self.seen)
        self.y = table[self.seen]
        self.settings = settings
        days = np.arange(len(table), dtype=float) if days is None else days
        self.gap = np.abs(days[:, None] - days[None])
        self.apart = apart
        self.k_t = (
            np.exp(-self.gap / settings["memory"])
            if settings["memory"]
            else np.eye(len(days))
        )
        self.k_s = settings["size"] ** 2 * np.exp(-apart / settings["reach"])
        self.noise = settings["noise"] ** 2
        self.rank = rank
        self.root = None

    def through(self, k_t, k_s, p):
        """H vec(K_t mat(H' p) K_s): zeros into the holes, two sides, pick up. `p` is (N, many)."""
        return self.sheets(p, k_t, k_s).reshape(p.shape[1], -1)[:, self.cells].T

    def everywhere(self, p):
        """The same product without picking up: (days, places, many)."""
        return self.sheets(p, self.k_t, self.k_s).transpose(1, 2, 0)

    def sheets(self, p, k_t, k_s):
        """The full tables, one after the other in memory, so that each side is one matrix product: (many, days, places)."""
        days, places = self.seen.shape
        sheet = np.zeros((p.shape[1], days * places))
        sheet[:, self.cells] = p.T
        return k_t @ (sheet.reshape(-1, places) @ k_s).reshape(-1, days, places)

    def times(self, p):
        """A p, with A = H K H' + noise."""
        return self.through(self.k_t, self.k_s, p) + self.noise * p

    def prepare(self):
        """The `rank` columns of the pivoted partial Cholesky factor, and the factor of the small matrix."""
        row, col = np.nonzero(self.seen)
        left = np.full(len(row), self.settings["size"] ** 2)
        root = np.zeros((len(row), self.rank))
        for r in range(self.rank):
            pivot = int(np.argmax(left))
            column = self.k_t[row, row[pivot]] * self.k_s[col, col[pivot]]
            column = (column - root[:, :r] @ root[pivot, :r]) / np.sqrt(left[pivot])
            root[:, r] = column
            left = np.maximum(left - column**2, 0.0)
        self.root = root
        small = self.noise * np.eye(self.rank) + root.T @ root
        self.small = cho_factor(small, lower=True)
        self.logdet_p = 2 * np.log(np.diag(self.small[0])).sum() + (
            len(row) - self.rank
        ) * np.log(self.noise)
        return self

    def unprepare(self, r):
        """P^-1 r, by Woodbury."""
        if self.root is None:
            return r
        return (r - self.root @ cho_solve(self.small, self.root.T @ r)) / self.noise

    def solve(self, b, tol=1e-4, most=2000, at_least=0):
        """Conjugate gradients on all columns of `b`, until every residual is below `tol` of its column."""
        b = b.reshape(len(self.y), -1)
        x, r = np.zeros_like(b), b.copy()
        z = self.unprepare(r)
        p, rz = z.copy(), (r * z).sum(0)
        stop, alphas, betas = tol * np.linalg.norm(b, axis=0), [], []
        for step in range(1, most + 1):
            q = self.times(p)
            alpha = rz / (p * q).sum(0)
            x += alpha * p
            r -= alpha * q
            z = self.unprepare(r)
            new = (r * z).sum(0)
            alphas.append(alpha)
            betas.append(new / rz)
            if step >= at_least and (np.linalg.norm(r, axis=0) <= stop).all():
                break
            p = z + betas[-1] * p
            rz = new
        return Solve(x, step, np.array(alphas), np.array(betas))

    def slopes_of(self, name):
        """The two small matrices after the derivative with respect to the log of one setting."""
        if name == "memory":
            return self.k_t * self.gap / self.settings["memory"], self.k_s
        if name == "reach":
            return self.k_t, self.k_s * self.apart / self.settings["reach"]
        return self.k_t, 2 * self.k_s

    def score(self, probes=16, seed=CONFIG["seed"], tol=1e-4):
        """The log marginal likelihood, the error of its determinant, and the steps.

        The probes are z ~ N(0, P), stretched to z' P^-1 z = N, which takes a part of the chance away and changes no
        mean. The determinant is that of P, which is exact, plus the mean over the probes of the quadrature that
        conjugate gradients leave behind.
        """
        if self.root is None:
            self.prepare()
        count = len(self.y)
        rng = np.random.default_rng(seed)
        z = self.root @ rng.standard_normal((self.rank, probes)) + np.sqrt(
            self.noise
        ) * rng.standard_normal((count, probes))
        z *= np.sqrt(count / (z * self.unprepare(z)).sum(0))
        found = self.solve(np.column_stack([self.y, z]), tol=tol)
        extra = [
            count * quadrature(found.alphas[:, i + 1], found.betas[:, i + 1])
            for i in range(probes)
        ]
        logdet = self.logdet_p + np.mean(extra)
        value = -0.5 * (self.y @ found.x[:, 0] + logdet + count * np.log(2 * np.pi))
        return (
            float(value),
            float(0.5 * np.std(extra, ddof=1) / np.sqrt(probes)),
            found.steps,
        )

    def slopes(self, names, probes=8, seed=CONFIG["seed_slopes"], tol=1e-4):
        """The slopes of the score by the logs of the settings, and the average information.

        tr(A^-1 dA) is the mean of u' dA u with u = A^-1 z and z ~ N(0, A). On a grid such a z is cheap, since the
        prior has no holes, and no other probe has a smaller error: that of the slopes is 1 / sqrt(probes) of what
        the data leave open. The information, 1/2 (dA_i v)' A^-1 (dA_j v), is that of Gilmour et al. (1995).
        """
        count, rng = len(self.y), np.random.default_rng(seed)
        z = self.prior(probes, rng)[self.seen] + np.sqrt(
            self.noise
        ) * rng.standard_normal((count, probes))
        both = self.solve(np.column_stack([self.y, z]), tol=tol).x
        both[:, 1:] *= np.sqrt(count / (both[:, 1:] * z).sum(0))
        moved = [
            2 * self.noise * both
            if n == "noise"
            else self.through(*self.slopes_of(n), both)
            for n in names
        ]
        parts = [(both * m).sum(0) for m in moved]
        first = np.column_stack([m[:, 0] for m in moved])
        return np.array(
            [0.5 * (p[0] - p[1:].mean()) for p in parts]
        ), 0.5 * first.T @ self.solve(first, tol=tol).x

    def prior(self, many, rng):
        """Tables from N(0, K), from the two small Cholesky factors: (days, places, many)."""
        root_t, root_s = np.linalg.cholesky(self.k_t), np.linalg.cholesky(self.k_s)
        return (
            root_t @ rng.standard_normal((many, *self.seen.shape)) @ root_s.T
        ).transpose(1, 2, 0)

    def weights(self, tol=1e-4):
        return self.solve(self.y, tol=tol).x

    def draws(self, many, seed=CONFIG["seed_draws"], tol=1e-3, chunk=16):
        """Possible tables that agree with the readings (Matheron's rule): (days, places, many)."""
        rng = np.random.default_rng(seed)
        parts = []
        for start in range(0, many, chunk):
            size = min(chunk, many - start)
            free = self.prior(size, rng)
            miss = (
                self.y[:, None]
                - free[self.seen]
                - np.sqrt(self.noise) * rng.standard_normal((len(self.y), size))
            )
            parts.append(free + self.everywhere(self.solve(miss, tol=tol).x))
        return np.concatenate(parts, axis=2)


def quadrature(alphas, betas):
    """e1' log(T) e1 of the tridiagonal matrix that conjugate gradients build on the way."""
    good = alphas > 0
    alphas, betas = alphas[good], betas[good]
    diagonal = 1 / alphas
    diagonal[1:] += betas[:-1] / alphas[:-1]
    off = np.sqrt(betas[:-1]) / alphas[:-1]
    values, vectors = eigh_tridiagonal(diagonal, off)
    return float((vectors[0] ** 2 * np.log(values)).sum())


def fit(table, apart, start=GUESS, probes=8, rank=300, most=15, say=False):
    """The settings where the slopes of the score vanish, by Newton steps with the average information as the curvature.

    The probes stay the same, so the slopes are smooth functions. We stop when a step promises less than 0.1 nats.
    """
    names = [n for n in NAMES if start[n]]
    logs = np.log([start[n] for n in names])
    for taken in range(1, most + 1):
        settings = dict(start) | dict(zip(names, np.exp(logs).tolist(), strict=True))
        sheet = Sheet(table, apart, settings, rank).prepare()
        slope, curve = sheet.slopes(names, probes)
        # a noise at the floor that wants to go lower stays there, and the others move without it
        free = np.array(
            [
                n != "noise" or settings[n] > FLOOR * 1.0001 or g > 0
                for n, g in zip(names, slope, strict=True)
            ]
        )
        step = np.zeros(len(names))
        step[free] = np.linalg.solve(curve[np.ix_(free, free)], slope[free])
        gain = 0.5 * float(slope @ step)
        if say:
            print(round(gain, 2), {n: round(settings[n], 4) for n in names}, flush=True)
        if gain < 0.1:
            break
        logs = logs + step * min(1.0, 0.7 / np.abs(step).max())
        logs[-1] = max(logs[-1], np.log(FLOOR))
    value, error, _ = sheet.score(probes)
    # how well the data know each setting, in percent
    known = dict(
        zip(names, (100 * np.sqrt(np.diag(np.linalg.inv(curve)))).tolist(), strict=True)
    )
    return settings, {
        "score": value,
        "score_error": error,
        "known_to_percent": known,
        "slopes": dict(zip(names, slope.tolist(), strict=True)),
        "gain_left": gain,
        "steps_taken": taken,
    }


def save(name, what):
    (HERE / "fits").mkdir(exist_ok=True)
    (HERE / "fits" / name).write_text(json.dumps(what, indent=1) + "\n")


def clock(call, repeats=1):
    """Seconds of the fastest of `repeats` calls, and what the last one gave."""
    best = np.inf
    for _ in range(repeats):
        start = time.perf_counter()
        out = call()
        best = min(best, time.perf_counter() - start)
    return best, out
