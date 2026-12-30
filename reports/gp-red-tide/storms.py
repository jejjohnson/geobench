"""When do the tropical storms of the Atlantic form? Events, counted in bins of four widths.

    pixi run dvc repro reports/gp-red-tide/dvc.yaml:storms

f is the logarithm of the rate, in storms per day and century, a periodic GP over the 365 days of the year. A bin of
Δ days that was watched for 55 seasons has the expected count rate × Δ × 0.55.
"""

import json

import jax
import jax.numpy as jnp
import numpy as np
import scipy.optimize as so
from jax.scipy.special import gammaln
from model import HERE, elsewhere, score, top

from geobench.tutorials.settings import read_settings


CONFIG = read_settings(__file__)


BINS = CONFIG["bins"]  # one day, five days, half a month, a month
YEAR = 365.0


def kernel(p, a, b):
    d = 2 * jnp.sin(jnp.pi * (a[:, None] - b[None]) / YEAR) / jnp.exp(p[2])
    return jnp.exp(2 * p[1] - 0.5 * d**2)


def fit(count, middle, watched):
    """The settings (mean, log size, log reach), and the map of f on every day. `watched` is in days × centuries."""
    y, x = jnp.asarray(count, float), jnp.asarray(middle)

    def events(y, f, extra):
        return y * (f + extra) - jnp.exp(f + extra) - gammaln(y + 1)

    extra = jnp.log(watched)
    table = lambda p: kernel(p, x, x) + 1e-6 * jnp.exp(2 * p[1]) * jnp.eye(len(x))
    down = jax.jit(
        jax.value_and_grad(
            lambda p: (
                -score(
                    events,
                    table(p),
                    p[0],
                    y,
                    jax.lax.stop_gradient(top(events, table(p), p[0], y, extra)[0]),
                    extra,
                )
            )
        )
    )
    best = so.minimize(
        lambda p: [np.asarray(v, float) for v in down(jnp.asarray(p))],
        [-1.0, 0.7, -1.0],
        jac=True,
        method="L-BFGS-B",
    )
    p = jnp.asarray(best.x)
    f, _ = top(events, table(p), p[0], y, extra)
    mean, t = elsewhere(
        events, table(p), p[0], y, f, extra, kernel(p, x, jnp.arange(YEAR) + 0.5)
    )
    return (
        best.x,
        np.asarray(mean),
        np.sqrt(np.asarray(jnp.exp(2 * p[1]) - (t**2).sum(0))),
    )


if __name__ == "__main__":
    with np.load(HERE / "data/storms.npz") as file:
        season, day = file["first"].T
    seasons = int(season.max() - season.min() + 1)
    yearly = np.bincount(season - season.min(), minlength=seasons)
    rows = []
    for bins in BINS:
        edges = np.linspace(0, YEAR, bins + 1)
        count = np.histogram(day + 0.5, edges)[0]
        p, mean, sd = fit(
            count, (edges[1:] + edges[:-1]) / 2, YEAR / bins * seasons / 100
        )
        top_day = int(mean.argmax())
        rows.append(
            dict(
                bins=bins,
                width=YEAR / bins,
                count=count.tolist(),
                mean=mean.round(4).tolist(),
                sd=sd.round(4).tolist(),
                settings=[round(float(v), 4) for v in (p[0], *np.exp(p[1:]))],
                peak=top_day,
                rate=float(np.exp(mean[top_day])),
                low=float(np.exp(mean[top_day] - 2 * sd[top_day])),
                high=float(np.exp(mean[top_day] + 2 * sd[top_day])),
            )
        )
        print({k: v for k, v in rows[-1].items() if k not in ("count", "mean", "sd")})
    said = dict(
        storms=len(day),
        seasons=seasons,
        yearly_mean=float(yearly.mean()),
        yearly_var=float(yearly.var(ddof=1)),
        rows=rows,
    )
    print({k: v for k, v in said.items() if k != "rows"})
    (HERE / "fits/storms.json").write_text(json.dumps(said, indent=1))
