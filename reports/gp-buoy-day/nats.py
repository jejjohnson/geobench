"""How far the simpler prior is from the one that we mean, for two weeks and for half a year.

    pixi run dvc repro reports/gp-buoy-day/dvc.yaml:nats

Writes `fits/nats.json`. Two weeks: the Kullback-Leibler distance between the two dense priors of the readings, and how
far the posterior mean moves. Half a year: the score of the filter as J or P grows, on the readings themselves.
"""

import json

import gaussx_infer as gi
import jax.numpy as jnp
import numpy as np
import scipy.linalg as sl
from model import (
    HALF,
    HERE,
    JUNE,
    STEP,
    matern32,
    meant,
    periodic,
    rbf,
    read,
    score,
    sea,
)

from geobench.tutorials.settings import read_settings


CONFIG = read_settings(__file__)


HARMONICS, NUMBERS = range(CONFIG["harmonics"]), range(*CONFIG["numbers"])


def simpler(gap, theta, harmonics=8, numbers=6):
    """The slow part and the day of a short state, as dense kernels of size one."""
    lags, back = np.unique(np.abs(gap), return_inverse=True)

    def table(kernel):
        return np.asarray(gi.sde_autocovariance(kernel, jnp.asarray(lags)))[
            back
        ].reshape(gap.shape)

    one = jnp.asarray(1.0)
    slow = table(gi.RBFSDE(one, jnp.asarray(theta["slow_memory"]), order=numbers))
    day = table(
        gi.PeriodicSDE(one, jnp.asarray(theta["shape"]), one, n_harmonics=harmonics)
    )
    return slow, day


def two_weeks(theta):
    water = read()["water"]
    inside = water[(water.index >= JUNE[0]) & (water.index < JUNE[1])].to_numpy()
    seen = np.isfinite(inside)
    x, y = np.arange(len(inside))[seen] * STEP, inside[seen] - inside[seen].mean()
    gap, noise = np.round(x[:, None] - x, 9), theta["noise"] ** 2 * np.eye(len(x))
    truth = meant(theta, gap)
    low = np.linalg.cholesky(truth + noise)
    mean = truth @ sl.cho_solve((low, True), y)

    def compare(kernel):
        other = np.linalg.cholesky(kernel + noise)
        inner = sl.solve_triangular(other, low, lower=True)
        nats = (
            0.5 * ((inner**2).sum() - len(x))
            + np.log(np.diag(other) / np.diag(low)).sum()
        )
        return dict(
            nats=float(nats),
            moved=float(np.abs(kernel @ sl.cho_solve((other, True), y) - mean).max()),
        )

    exact_slow, exact_day = (
        rbf(gap, theta["slow_memory"]),
        periodic(gap, theta["shape"]),
    )
    scaled = np.sqrt(5) * np.abs(gap) / theta["slow_memory"]
    materns = (
        np.exp(-np.abs(gap) / theta["slow_memory"]),
        matern32(gap, theta["slow_memory"]),
        (1 + scaled + scaled**2 / 3) * np.exp(-scaled),
    )
    return dict(
        readings=len(x),
        J=[
            compare(
                meant(
                    theta, gap, slow=exact_slow, day=simpler(gap, theta, harmonics=j)[1]
                )
            )
            for j in HARMONICS
        ],
        P=[
            compare(
                meant(theta, gap, slow=simpler(gap, theta, numbers=p)[0], day=exact_day)
            )
            for p in NUMBERS
        ],
        matern=[compare(meant(theta, gap, slow=one, day=exact_day)) for one in materns],
    )


def half_a_year(theta):
    water = read()["water"]
    y = water[water.index < HALF].to_numpy()
    seen = np.isfinite(y)
    y = y - y[seen].mean()

    def lost(models):
        best = float(score(theta, (6, "rbf", 6), y, seen))
        return [best - float(score(theta, one, y, seen)) for one in models]

    return dict(
        J=lost([(j, "rbf", 6) for j in HARMONICS]),
        P=lost([(6, "rbf", p) for p in NUMBERS]),
        matern=lost([(6, "matern", n) for n in (1, 2, 3)]),
    )


if __name__ == "__main__":
    best = json.loads((HERE / "fits/settings.json").read_text(encoding="utf-8"))[
        "page"
    ]["theta"]
    out = dict(
        two_weeks=two_weeks(best),
        half_a_year=half_a_year(best),
        state=sea(best).state_dim,
    )
    (HERE / "fits/nats.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
    for name in ("J", "P", "matern"):
        print(
            name,
            *(
                f"{one['nats']:.3g} ({one['moved']:.1e} °C)"
                for one in out["two_weeks"][name]
            ),
        )
        print("  half a year", *(f"{one:.3g}" for one in out["half_a_year"][name]))
