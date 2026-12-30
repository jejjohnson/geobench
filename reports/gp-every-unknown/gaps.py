"""The gaps at 10 m: what we believe about a reading that is missing because it was cold.

    pixi run dvc repro reports/gp-every-unknown/dvc.yaml:gaps

The water of the upper 20 m is mixed in winter, so the reading at 20 m is the truth we check against.
The model never sees it.
"""

import numpy as np
import pandas as pd
from model import HERE, apart, load, sample
from scipy.linalg import cholesky, solve_triangular
from scipy.optimize import minimize
from scipy.special import expit

from geobench.tutorials.kernels import matern
from geobench.tutorials.settings import read_settings


CONFIG = read_settings(__file__)


FLOOR = CONFIG[
    "floor"
]  # °C, just below the freezing point of this water: no reading can be colder
SWEEPS, WARM_UP, THIN, SEED = (
    CONFIG["sweeps"],
    CONFIG["warm_up"],
    CONFIG["thin"],
    CONFIG["seed"],
)


class Gaps:
    """The missing temperatures and the three numbers that say when a reading goes missing, from a white vector."""

    def __init__(self, seen, mean, factor):
        self.seen, self.mean, self.factor, self.blocks = (
            seen,
            mean,
            factor,
            [np.arange(len(mean)), np.arange(len(mean), len(mean) + 3)],
        )

    def unpack(self, u):
        n = len(self.mean)
        share, limit, width = (
            expit(1.5 * u[n]),
            -1.6 + 0.3 * u[n + 1],
            0.1 * np.exp(u[n + 2]),
        )
        return (
            FLOOR + np.exp(np.minimum(self.mean + self.factor @ u[:n], 3)),
            share,
            limit,
            width,
        )

    def __call__(self, u):
        missing, share, limit, width = self.unpack(u)
        return (
            np.log(share * expit((limit - missing) / width) + 1e-300).sum()
            + np.log1p(-share * expit((limit - self.seen) / width)).sum()
        )

    def moving(self, u, block):
        return self


def in_logs(settings, one, two):
    """Covariance of log(temperature above the floor) at two sets of (km, km, day)."""
    size, width, memory = settings
    return 4.0 + size**2 * matern(apart(one[:, :2], two[:, :2]), width) * np.exp(
        -np.abs(one[:, None, 2] - two[None, :, 2]) / memory
    )


if __name__ == "__main__":
    floats, now = load()
    now = now.dropna(subset=["t20"]).reset_index(drop=True)
    x, seen = now[["east", "north", "day"]].to_numpy(), now["t10"].notna().to_numpy()
    y, truth = now["t10"].to_numpy()[seen], now["t20"].to_numpy()
    print(
        len(now),
        "profiles, 10 m missing in",
        (~seen).sum(),
        "; 10 m against 20 m",
        np.abs(y - truth[seen]).max(),
        np.median(np.abs(y - truth[seen])),
    )
    z = np.log(y - FLOOR)

    def lost(logs):
        *settings, noise = np.exp(logs)
        low = cholesky(
            in_logs(settings, x[seen], x[seen]) + (noise**2 + 1e-8) * np.eye(len(z)),
            lower=True,
        )
        a = solve_triangular(low, z, lower=True)
        return 0.5 * a @ a + np.log(np.diag(low)).sum()

    best = np.exp(
        minimize(
            lost,
            np.log([1.5, 500, 300, 0.2]),
            method="Nelder-Mead",
            options=dict(maxiter=500),
        ).x
    )
    *settings, noise = best
    a = in_logs(settings, x[seen], x[seen]) + noise**2 * np.eye(len(z))
    weights = np.linalg.solve(a, in_logs(settings, x[seen], x[~seen])).T
    left = (
        in_logs(settings, x[~seen], x[~seen])
        + noise**2 * np.eye((~seen).sum())
        - weights @ in_logs(settings, x[seen], x[~seen])
    )
    model, rng = (
        Gaps(y, weights @ z, np.linalg.cholesky(left)),
        np.random.default_rng(SEED),
    )
    ignored = FLOOR + np.exp(
        np.minimum(
            model.mean + rng.standard_normal((4000, len(left))) @ model.factor.T, 3
        )
    )
    states = [
        model.unpack(u)
        for i, u in enumerate(sample(model, np.zeros(len(left) + 3), SWEEPS, rng))
        if i >= WARM_UP and i % THIN == 0
    ]
    reason, when = np.array([s[0] for s in states]), np.array([s[1:] for s in states])
    print(
        "settings",
        best.round(2),
        "share, limit, width",
        np.percentile(when, [5, 50, 95], 0).round(2).tolist(),
    )
    for name, draws in (("ignored", ignored), ("with the reason", reason)):
        every = (draws.sum(1) + y.sum()) / len(now)
        inside = np.mean(
            (np.percentile(draws, 5, 0) < truth[~seen])
            & (truth[~seen] < np.percentile(draws, 95, 0))
        )
        print(
            name,
            "mean of all",
            every.mean().round(3),
            every.std().round(3),
            "error of a gap",
            np.sqrt(np.mean((draws.mean(0) - truth[~seen]) ** 2)).round(3),
            "bias",
            (draws.mean(0) - truth[~seen]).mean().round(3),
            "in the 90 % bar",
            inside.round(2),
        )
    print("seen only", y.mean().round(3), "truth", truth.mean().round(3))

    # the same floats, in warm and in cold water, all years
    those = floats[floats["float"].isin(now["float"]) & (floats["lat"] < -57)].dropna(
        subset=["t20"]
    )
    those = those.assign(cold=those["t20"] < -1.7, missing=those["t10"].isna())
    table = (
        those.groupby(["float", "cold"])["missing"]
        .agg(["mean", "size"])
        .unstack()
        .dropna()
    )
    table = table[(table["size"] >= 8).all(axis=1)]
    print(
        len(table),
        "floats seen in both: missing in warm, in cold water",
        table["mean"].mean().round(3).to_dict(),
    )
    pd.DataFrame(dict(east=x[~seen, 0], north=x[~seen, 1], truth=truth[~seen], ignored=ignored.mean(0), ignored_low=np.percentile(ignored, 5, 0), ignored_high=np.percentile(ignored, 95, 0),
        reason=reason.mean(0), reason_low=np.percentile(reason, 5, 0), reason_high=np.percentile(reason, 95, 0))).to_csv(HERE / "fits/gaps.csv", index=False, float_format="%.4f")  # fmt: skip
    pd.DataFrame(when, columns=["share", "limit", "width"]).to_csv(
        HERE / "fits/when.csv", index=False, float_format="%.4f"
    )
