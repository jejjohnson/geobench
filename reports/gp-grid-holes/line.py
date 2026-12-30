"""One line through the bay, 45.6 N, where the full matrix still fits: the page's way against the dense solve.

    pixi run dvc repro reports/gp-grid-holes/dvc.yaml:line

Writes `fits/line.json`.
"""

import json

import numpy as np
from model import HERE, NAMES, Sheet, bay, centred, distances, save
from scipy.linalg import cho_factor, cho_solve

from geobench.tutorials.settings import read_settings


CONFIG = read_settings(__file__)


LINE = CONFIG["line"]  # degrees N


class FullGrid(Sheet):
    """Prepared with the exact solve on the full grid: zeros into the holes, two eigendecompositions, pick up."""

    def prepare(self):
        self.l_t, self.q_t = np.linalg.eigh(self.k_t)
        self.l_s, self.q_s = np.linalg.eigh(self.k_s)
        return self

    def unprepare(self, r):
        shrink = 1 / (np.outer(self.l_t, self.l_s) + self.noise)
        out = np.empty_like(r)
        for i in range(r.shape[1]):
            sheet = np.zeros(self.seen.shape)
            sheet[self.seen] = r[:, i]
            full = self.q_t @ (shrink * (self.q_t.T @ sheet @ self.q_s)) @ self.q_s.T
            out[:, i] = full[self.seen]
        return out


def slopes_from_p(sheet, names, probes, seed):
    """The traces of the slopes with probes from the preconditioner, z ~ N(0, P): the mean of (A^-1 z)' dA (P^-1 z)."""
    rng = np.random.default_rng(seed)
    z = sheet.root @ rng.standard_normal((sheet.rank, probes)) + np.sqrt(
        sheet.noise
    ) * rng.standard_normal((len(sheet.y), probes))
    w, ready = sheet.solve(z).x, sheet.unprepare(z)
    moved = [
        2 * sheet.noise * ready
        if n == "noise"
        else sheet.through(*sheet.slopes_of(n), ready)
        for n in names
    ]
    return np.array([-0.5 * (w * m).sum(0).mean() for m in moved])


def along(table, km, sea):
    """The places on the row of the map closest to `LINE`."""
    with np.load(HERE / "data" / "bay.npz") as file:
        row = int(np.argmin(np.abs(file["lat"] - LINE)))
    on = np.nonzero(sea)[0] == row
    return table[:, on], km[on]


if __name__ == "__main__":
    settings = json.loads((HERE / "fits" / "settings.json").read_text())["settings"]
    table, km = along(*bay())
    table, _ = centred(table)
    grid = Sheet(table, distances(km), settings, rank=100).prepare()
    d, s = np.nonzero(grid.seen)
    a = grid.k_t[np.ix_(d, d)] * grid.k_s[np.ix_(s, s)] + grid.noise * np.eye(len(d))
    root = cho_factor(a, lower=True)
    weights = cho_solve(root, grid.y)
    dense = grid.everywhere(weights[:, None])[:, :, 0]
    logdet = 2 * np.log(np.diag(root[0])).sum()
    score = -0.5 * (grid.y @ weights + logdet + len(d) * np.log(2 * np.pi))
    # the variance of every cell: k - |L^-1 K H'|^2, a column at a time in blocks of days
    days, places = grid.seen.shape
    variance = np.empty((days, places))
    for day in range(days):
        block = (grid.k_t[day, d] * grid.k_s[:, s]).T
        variance[day] = np.diag(grid.k_s) - (block * cho_solve(root, block)).sum(0)
    out = {
        "readings": len(d),
        "holes": int((~grid.seen).sum()),
        "places": places,
        "score_dense": float(score),
    }
    for tol in (1e-2, 1e-4, 1e-6):
        found = grid.solve(grid.y, tol=tol)
        guess = grid.everywhere(found.x)[:, :, 0]
        out[f"tol_{tol:g}"] = {
            "steps": found.steps,
            "largest_difference": float(np.abs(guess - dense).max()),
        }
    for probes in (10, 100):
        value, error, _ = grid.score(probes, seed=CONFIG["seed"])
        out[f"score_{probes}"] = {"score": float(value), "error": float(error)}
    spread = grid.draws(64).std(axis=2, ddof=1)
    ratio = spread / np.sqrt(variance)
    out["draws_64"] = {
        "mean_ratio": float(ratio.mean()),
        "sd_ratio": float(ratio.std()),
    }
    out["steps"] = {
        "plain": Sheet(table, distances(km), settings).solve(grid.y).steps,
        "full_grid": FullGrid(table, distances(km), settings)
        .prepare()
        .solve(grid.y)
        .steps,
    }
    for rank in (100, 300):
        out["steps"][f"rank_{rank}"] = (
            Sheet(table, distances(km), settings, rank).prepare().solve(grid.y).steps
        )
    # the error of the slopes with eight probes, from 20 repeats: draws from the prior against draws from P
    from_prior = np.std(
        [grid.slopes(NAMES, 8, seed)[0] for seed in range(20)], axis=0, ddof=1
    )
    from_p = np.std(
        [slopes_from_p(grid, NAMES, 8, seed) for seed in range(20)], axis=0, ddof=1
    )
    out["slope_errors_8"] = {
        "prior": dict(zip(NAMES, from_prior.tolist(), strict=True)),
        "preconditioner": dict(zip(NAMES, from_p.tolist(), strict=True)),
    }
    save("line.json", out)
    print(json.dumps(out, indent=1))
