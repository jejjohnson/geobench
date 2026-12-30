"""The small examples of the page: the patterns on all readings, and every simpler prior against the exact GP on 5,000.

    pixi run dvc repro reports/gp-ozone-hole/dvc.yaml:explain

They use the page's first guesses for the settings, as its steps do.
"""

import json

import numpy as np
import scipy.sparse as sp
from model import (
    GUESS,
    HERE,
    HOLE,
    ORBITS,
    RIM,
    SEED,
    Kiss,
    Nystrom,
    Waves,
    add_up,
    centres,
    exact,
    flat,
    kernel,
    map_places,
    raster,
    read_day,
    solve,
)
from scipy.linalg import cholesky, solve_triangular

from geobench.tutorials.settings import read_settings


CONFIG = read_settings(__file__)


JUDGE = CONFIG["judge"]
COUNTS = CONFIG["counts"]
WEDGE_COUNTS = CONFIG["wedge_counts"]
STEPS = CONFIG["steps"]
WEDGE = CONFIG[
    "wedge"
]  # degrees east, and km from the pole: the readings that are taken away


def rings_and_waves(day, y, waves):
    """The patterns fitted to all readings: how much they miss, and their map."""
    patterns = Waves(waves, GUESS)
    after = solve(
        patterns, add_up(patterns, day.where, y, np.full(len(y), GUESS.noise**-2))
    )
    weights = solve_triangular(after.root, after.c, lower=True, trans="T")
    missed = sum(
        ((y[rows] - patterns.at(day.where[rows]) @ weights) ** 2).sum()
        for rows in (day.orbit == orbit for orbit in range(ORBITS))
    )
    return (
        len(weights),
        float(np.sqrt(missed / len(y))),
        patterns.at(centres()[0]) @ weights,
    )


class Judge:
    """The exact GP on the 5,000 readings, and how far a simpler prior is from it."""

    def __init__(self, x, y, new):
        self.x, self.y, self.new = x, y, new
        self.A = kernel(x, x, GUESS) + GUESS.noise**2 * np.eye(len(y))
        self.root = cholesky(self.A, lower=True)
        self.score, self.mean, self.var = exact(x, y, GUESS, new)

    def compare(self, patterns, fitc=False):
        U = patterns.at(self.x)
        lost = np.maximum(GUESS.size**2 - (U**2).sum(1), 0)
        errors = GUESS.noise**2 + fitc * lost
        after = solve(patterns, add_up(patterns, self.x, self.y, 1 / errors))
        mean, var, away = after.predict(self.new)
        # KL(p ‖ p̃) = ½ (tr(Ã⁻¹ A) − N + log|Ã| − log|A|), with Ã⁻¹ = D⁻¹ − D⁻¹ U B⁻¹ Uᵀ D⁻¹
        V = solve_triangular(after.root, (U / errors[:, None]).T, lower=True)
        trace = (np.diag(self.A) / errors).sum() - np.einsum("ij,ij->", V @ self.A, V)
        logdets = (
            2 * np.log(np.diag(after.root)).sum()
            + np.log(errors).sum()
            - 2 * np.log(np.diag(self.root)).sum()
        )
        return dict(
            M=U.shape[1], a=patterns.step, kl=0.5 * (trace - len(self.y) + logdets), rms=np.sqrt(((mean - self.mean) ** 2).mean()), worst=np.abs(mean - self.mean).max(),
            sd=np.sqrt(var).mean(), sdc=np.sqrt(var + np.maximum(away, 0)).mean(), score=after.score, lost=np.sqrt(lost.mean()),
        )  # fmt: skip


def linear_weights(patterns, x):
    """`W` with the four closest grid points, on the grid of `patterns`."""
    cell = np.floor((x - patterns.low) / patterns.step).astype(int)
    t = (x - patterns.low) / patterns.step - cell
    wx, wy = np.stack([1 - t[:, 0], t[:, 0]], -1), np.stack([1 - t[:, 1], t[:, 1]], -1)
    columns = (
        (cell[:, 1, None, None] + np.arange(2)[:, None]) * patterns.n
        + cell[:, 0, None, None]
        + np.arange(2)
    )
    return sp.csr_matrix(
        (
            (wy[:, :, None] * wx[:, None, :]).ravel(),
            columns.ravel(),
            4 * np.arange(len(x) + 1),
        ),
        (len(x), patterns.n**2),
    )[:, patterns.used]


def ring_with_a_wedge(x, y):
    """The error bars along 55° S when nobody looked between 60 and 120° E."""
    angle = np.degrees(np.arctan2(*x.T))
    seen = ~((angle > WEDGE[0]) & (angle < WEDGE[1]) & (np.hypot(*x.T) > WEDGE[2]))
    ring = flat(-55.0, np.arange(-180, 181, 2.0))
    out = dict(
        readings=int(seen.sum()),
        exact=np.sqrt(exact(x[seen], y[seen], GUESS, ring)[2]).round(2).tolist(),
        low=[],
    )
    for count in WEDGE_COUNTS:
        patterns = Nystrom(count, GUESS)
        _, var, lost = solve(
            patterns,
            add_up(patterns, x[seen], y[seen], np.full(seen.sum(), GUESS.noise**-2)),
        ).predict(ring)
        out["low"].append(
            dict(
                M=len(patterns.places),
                sor=np.sqrt(var).round(2).tolist(),
                dtc=np.sqrt(var + np.maximum(lost, 0)).round(2).tolist(),
            )
        )
    return out


if __name__ == "__main__":
    day = read_day()
    y = day.ozone - day.ozone.mean()
    count, mean = raster(day.where, day.ozone)
    seen = [
        np.packbits(raster(day.where[day.orbit == orbit], y[day.orbit == orbit])[0] > 0)
        for orbit in range(ORBITS)
    ]
    inside = np.sqrt(
        ((day.ozone - day.ozone.mean()) ** 2).mean()
        - (count * (mean - day.ozone.mean()) ** 2).sum() / len(y)
    )
    said = dict(
        N=len(y),
        level=day.ozone.mean(),
        std=y.std(),
        low=day.ozone.min(),
        high=day.ozone.max(),
        rim=RIM,
        in_cell=inside,
        counted=float(((count > 0) & (mean < HOLE)).sum() * 1e-2),
        empty=int((centres()[1] & (count == 0)).sum()),
    )
    waves = [rings_and_waves(day, y, w) for w in range(5)]
    said["waves"] = [dict(M=M, rms=rms) for M, rms, _ in waves]

    few = np.random.default_rng(SEED).choice(len(y), JUDGE, replace=False)
    x, z = day.where[few], y[few]
    judge = Judge(x, z, map_places(200.0))
    said["exact"] = dict(score=judge.score, sd=np.sqrt(judge.var).mean())
    eigen = np.linalg.eigvalsh(judge.A) - GUESS.noise**2
    said["exact"]["numbers_that_count"] = (eigen / (eigen + GUESS.noise**2)).sum()
    said["nystrom"] = [judge.compare(Nystrom(count, GUESS)) for count in COUNTS]
    said["fitc"] = [judge.compare(Nystrom(count, GUESS), fitc=True) for count in COUNTS]
    K = judge.A - GUESS.noise**2 * np.eye(JUDGE)
    said["kiss"] = []
    for step in STEPS:
        patterns = Kiss(float(step), GUESS)
        K_ZZ = kernel(patterns.places, patterns.places, GUESS)
        gaps = [
            np.abs(W @ (W @ K_ZZ).T - K).max()
            for W in (patterns.weights(x), linear_weights(patterns, x))
        ]
        said["kiss"].append(
            judge.compare(patterns)
            | dict(G=patterns.n**2, gap=gaps[0], gap_linear=gaps[1])
        )
        print(step, said["kiss"][-1], flush=True)
    said["ring"] = ring_with_a_wedge(x, z)
    (HERE / "fits/explain.json").write_text(
        json.dumps(said, indent=1, default=float) + "\n"
    )
    np.savez_compressed(
        HERE / "fits/explain.npz",
        count=count,
        mean=mean,
        seen=seen,
        waves=[field + day.ozone.mean() for _, _, field in waves],
    )
    print(json.dumps(said, default=float)[:3000])
