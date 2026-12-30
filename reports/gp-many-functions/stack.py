"""Temperature as a function of height, where the height is a GP too: a stack of two.

    pixi run dvc repro reports/gp-many-functions/dvc.yaml:stack

The first layer is the height after the satellites and the currents of the buoys. The second is a curve
from height to temperature, f₂, learned from the buoys, plus the temperature's own map. The height is
only known up to an error, and there are three ways to send it through the curve:

- `plug`: put the best height in and forget its error;
- `sigma`: average the covariance of the curve over a few chosen heights (Gauss-Hermite points);
- `draws`: draw whole height maps and average the answers, each with its weight.

Writes `fits/stack.npz` (maps and curves), `fits/stack.csv` (scores) and `fits/stack_left_out.csv`.
"""

from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd
from fit import everything
from model import HERE, LEVEL_C, NAMES, SPREAD, START, apart, memory
from scipy.linalg import cholesky, solve_triangular
from scipy.optimize import minimize

from geobench.tutorials.kernels import matern
from geobench.tutorials.settings import read_settings


CONFIG = read_settings(__file__)


WARM = ("own", "own_wide", "own_days", "noise_warmth", "curve", "curve_wide")
PICK = np.array([NAMES.index(name) for name in WARM])
POINTS, WEIGHTS = np.polynomial.hermite_e.hermegauss(7)
WEIGHTS = WEIGHTS / WEIGHTS.sum()
DRAWS = CONFIG["draws"]


class Stack:
    """The second layer: the temperatures `y` at heights known as a Gaussian, `mean` and `cov` (readings first)."""

    def __init__(self, mean, cov, var, at, day, y):
        self.n, self.mean, self.cov, self.y = len(y), mean, cov, y
        # the error of the difference of two heights, which is all that the curve's covariance looks at
        self.gap_var = np.maximum(var[:, None] + var[None, : self.n] - 2 * cov, 0)
        np.fill_diagonal(self.gap_var, 0)
        self.var, self.at, self.day, self.r = var, at, day, apart(at, at[: self.n])

    def own(self, t, some, use):
        K = matern(self.r[some][:, use], t["own_wide"], 2.5) * memory(
            self.day[some], self.day[: self.n][use], t["own_days"]
        )
        return LEVEL_C**2 + t["own"] ** 2 * K

    def curve(self, t, some, use, how):
        gap = self.mean[some][:, None] - self.mean[: self.n][use][None]
        if how == "plug":
            return t["curve"] ** 2 * np.exp(-0.5 * (gap / t["curve_wide"]) ** 2)
        error = np.sqrt(self.gap_var[some][:, use])
        return t["curve"] ** 2 * sum(
            w * np.exp(-0.5 * ((gap + error * x) / t["curve_wide"]) ** 2)
            for x, w in zip(POINTS, WEIGHTS, strict=True)
        )

    def fit(self, use, how, start=START[PICK]):
        some = np.flatnonzero(use)

        def loss(u):
            t = dict(zip(WARM, np.exp(u), strict=True))
            L = cholesky(
                self.own(t, some, use)
                + self.curve(t, some, use, how)
                + t["noise_warmth"] ** 2 * np.eye(len(some)),
                lower=True,
            )
            z = solve_triangular(L, self.y[use], lower=True)
            score = (
                -0.5 * z @ z
                - np.log(np.diag(L)).sum()
                - 0.5 * len(z) * np.log(2 * np.pi)
            )
            return -score + 0.5 * np.sum(((u - START[PICK]) / SPREAD[PICK]) ** 2), score

        found = minimize(
            lambda u: loss(u)[0], start, method="L-BFGS-B", options=dict(maxiter=60)
        )
        return found.x, loss(found.x)[1]

    def predict(self, u, use, some, how):
        """Mean and variance of the temperature (without noise) at the rows `some`."""
        if how == "draws":
            return self.predict_draws(u, use, some)
        t, few = dict(zip(WARM, np.exp(u), strict=True)), np.flatnonzero(use)
        A = (
            self.own(t, few, use)
            + self.curve(t, few, use, how)
            + t["noise_warmth"] ** 2 * np.eye(len(few))
        )
        cross = self.own(t, some, use) + self.curve(t, some, use, how)
        gain = np.linalg.solve(A, cross.T)
        return gain.T @ self.y[use], LEVEL_C**2 + t["own"] ** 2 + t[
            "curve"
        ] ** 2 - np.einsum("ij,ji->i", cross, gain)

    def predict_draws(self, u, use, some, count=DRAWS, seed=CONFIG["seed"]):
        """One solve per drawn height map. A row's height is drawn given the drawn heights of the readings."""
        t, few, rng = (
            dict(zip(WARM, np.exp(u), strict=True)),
            np.flatnonzero(use),
            np.random.default_rng(seed),
        )
        inner = self.cov[few][:, use] + 1e-3 * np.eye(len(few))
        L = cholesky(inner, lower=True)
        reach = np.linalg.solve(inner, self.cov[some][:, use].T).T
        rest = np.sqrt(
            np.maximum(
                self.var[some] - np.einsum("ij,ij->i", reach, self.cov[some][:, use]), 0
            )
        )
        base, cross0 = (
            self.own(t, few, use) + t["noise_warmth"] ** 2 * np.eye(len(few)),
            self.own(t, some, use),
        )
        means, variances, logs = [], [], []
        for _ in range(count):
            step = L @ rng.standard_normal(len(few))
            z, z_new = (
                self.mean[few] + step,
                self.mean[some] + reach @ step + rest * rng.standard_normal(len(some)),
            )
            C = cholesky(
                base
                + t["curve"] ** 2
                * np.exp(-0.5 * ((z[:, None] - z[None]) / t["curve_wide"]) ** 2),
                lower=True,
            )
            cross = cross0 + t["curve"] ** 2 * np.exp(
                -0.5 * ((z_new[:, None] - z[None]) / t["curve_wide"]) ** 2
            )
            white = solve_triangular(C, self.y[use], lower=True)
            half = solve_triangular(C, cross.T, lower=True)
            means.append(half.T @ white)
            variances.append(
                LEVEL_C**2 + t["own"] ** 2 + t["curve"] ** 2 - (half**2).sum(0)
            )
            logs.append(-0.5 * white @ white - np.log(np.diag(C)).sum())
        w = np.exp(np.array(logs) - max(logs))
        w /= w.sum()
        self.worth = 1 / np.sum(w**2)  # how many equally weighted draws these are worth
        means, variances = np.array(means), np.array(variances)
        mean = w @ means
        return mean, w @ (variances + (means - mean) ** 2)

    def line(self, u, use, how, heights):
        """The curve itself, on known heights: mean and error of f₂ with the overall level."""
        t, few = dict(zip(WARM, np.exp(u), strict=True)), np.flatnonzero(use)
        A = (
            self.own(t, few, use)
            + self.curve(t, few, use, how)
            + t["noise_warmth"] ** 2 * np.eye(len(few))
        )
        gap, var = (
            heights[:, None] - self.mean[: self.n][use][None],
            0 if how == "plug" else self.var[: self.n][use][None],
        )
        wide = t["curve_wide"] ** 2 + var
        cross = LEVEL_C**2 + t["curve"] ** 2 * np.sqrt(
            t["curve_wide"] ** 2 / wide
        ) * np.exp(-0.5 * gap**2 / wide)
        gain = np.linalg.solve(A, cross.T)
        return gain.T @ self.y[use], LEVEL_C**2 + t["curve"] ** 2 - np.einsum(
            "ij,ji->i", cross, gain
        )


def first_layer(model, n, m, use):
    """The height at the buoys and on the map, after the satellites and the currents of the buoys in `use`."""
    flow = np.concatenate([np.zeros(n, bool), use, use])
    some = np.concatenate(
        [np.arange(n), 3 * n + np.arange(m)]
    )  # the rows that read a height
    p, _ = model.fit((0, 1), np.tile(use, 3))
    _, _, cross, noise = model.parts(p, (0, 1), flow)
    A = cross[: 3 * n][flow] + np.diag(noise[flow] ** 2)
    C = model.cov[some][:, flow]
    gain = np.linalg.solve(A, C.T)
    mean = model.mean[some] + gain.T @ (model.y[flow] - model.mean[: 3 * n][flow])
    var = model.var[some] - np.einsum("ij,ji->i", C, gain)
    return Stack(
        mean,
        model.cov[some][:, :n] - C @ gain[:, :n],
        var,
        model.at[some],
        model.day[some],
        model.y[:n],
    )


def one_group(model, n, use, starts):
    """A hidden group: neither its currents nor its temperatures are seen, and all settings are fitted again."""
    layer, out = first_layer(model, n, 0, use), np.flatnonzero(~use)
    found = {}
    for how, start in starts.items():
        u = layer.fit(use, "plug" if how == "plug" else "sigma", start)[0]
        mean, var = layer.predict(u, use, out, how)
        found[how] = mean, np.sqrt(var + np.exp(u[WARM.index("noise_warmth")]) ** 2)
    return found


if __name__ == "__main__":
    model, buoys, grid, level = everything()
    n, m = len(buoys), len(grid)
    everyone, group = np.ones(n, bool), buoys["group"].to_numpy()
    on_map, heights = np.arange(n, n + m), np.linspace(0, 180, 91) - level[0]
    stack = first_layer(model, n, m, everyone)
    mean, var = stack.mean, stack.var
    kept, scores, left, starts = {}, [], [], {}
    (
        kept["height"],
        kept["height_sd"],
        kept["height_at_buoys"],
        kept["height_at_buoys_sd"],
    ) = mean[n:], np.sqrt(var[n:]), mean[:n], np.sqrt(var[:n])
    for how in ("plug", "sigma", "draws"):
        u, score = stack.fit(everyone, "plug" if how == "plug" else "sigma")
        starts[how] = u
        guess, spread = stack.predict(u, everyone, on_map, how)
        kept[how], kept[how + "_sd"] = guess, np.sqrt(spread)
        scores.append(
            dict(
                how=how,
                score=np.nan if how == "draws" else score,
                worth=getattr(stack, "worth", np.nan),
                **dict(zip(WARM, np.exp(u), strict=True)),
            )
        )
        if how != "draws":
            kept["line_" + how], spread = stack.line(u, everyone, how, heights)
            kept["line_" + how + "_sd"] = np.sqrt(spread)
    names = np.unique(group)
    with ProcessPoolExecutor(4) as pool:
        hidden = list(
            pool.map(
                one_group,
                *zip(*[(model, n, group != g, starts) for g in names], strict=True),
            )
        )
    for how in starts:
        for g, found in zip(names, hidden, strict=True):
            out, (guess, sd) = group == g, found[how]
            left.append(
                pd.DataFrame(
                    dict(
                        how=how,
                        buoy=buoys["buoy"][out],
                        group=g,
                        truth=stack.y[out],
                        guess=guess,
                        sd=sd,
                    )
                )
            )
    np.savez_compressed(
        HERE / "fits/stack.npz",
        **{key: value.astype(np.float32) for key, value in kept.items()},
    )
    pd.DataFrame(scores).to_csv(
        HERE / "fits/stack.csv", index=False, float_format="%.5g"
    )
    pd.concat(left).to_csv(
        HERE / "fits/stack_left_out.csv", index=False, float_format="%.5f"
    )
