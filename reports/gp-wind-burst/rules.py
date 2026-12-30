"""How good is a rule with so many points? The mean speed of a stretch of track that depends on 2 to 32 hidden numbers.

The Gaussians are real: what the buoys say about the wind behind 60 readings, before any speed is used. A reading is cut
into 1 to 16 pieces of 50 km, so D = 2 to 32. The answer to compare with comes from 400,000 pairs of random draws.
Also the Gauss–Hermite rule on one number, for four functions, against closed forms.
"""

import json

import jax
import jax.numpy as jnp
import numpy as np
from model import (
    END,
    HERE,
    SEED,
    START,
    altimeters,
    ask_buoys,
    buoys,
    cubature,
    fifth,
    hermite,
    settings,
    speed,
    squalls,
    unscented,
)
from scipy.stats import norm

from geobench.tutorials.settings import read_settings


CONFIG = read_settings(__file__)


LENGTHS = list(CONFIG["lengths"])
READINGS = CONFIG["readings"]
MOST = CONFIG["most"]  # points


def track(middle, slope, pieces):
    """`pieces` places every 50 km along a track through `middle`."""
    s = (np.arange(pieces) - (pieces - 1) / 2) * 50.0
    return middle + s[:, None] * slope


def truth(mean, root, key):
    def some(k):
        z = jax.random.normal(k, (4000, len(mean)))
        # pairs z and −z: the straight part of the function cancels
        up, down = (
            speed((mean + s * z @ root.T).reshape(4000, -1, 2)) for s in (1, -1)
        )
        h = 0.5 * (up + down)
        return h.mean(), (up**2 + down**2).mean() / 2, h.var()

    a, b, c = jax.lax.map(some, jax.random.split(key, 100))
    return a.mean(), jnp.sqrt(b.mean() - a.mean() ** 2), jnp.sqrt(c.mean() / 400_000)


def by_rule(rule, mean, root):
    points, weights = rule
    h = speed((mean + points @ root.T).reshape(len(points), -1, 2))
    m = weights @ h
    return m, jnp.sqrt(jnp.maximum(weights @ (h - m) ** 2, 0))


def line():
    """Error of p points for the mean of g(f), f ~ N(1, 1.5²)."""
    m, s = 1.0, 1.5
    cases = {
        "square": (lambda f: f**2, m**2 + s**2),
        "exp": (np.exp, np.exp(m + s**2 / 2)),
        "length": (
            abs,
            s * np.sqrt(2 / np.pi) * np.exp(-(m**2) / 2 / s**2)
            + m * (1 - 2 * norm.cdf(-m / s)),
        ),
        "step": (lambda f: 1.0 * (f > 2), norm.sf((2 - m) / s)),
    }
    out = {}
    for name, (g, exact) in cases.items():
        row = []
        for order in range(1, 41):
            x, w = np.polynomial.hermite_e.hermegauss(order)
            row.append(float(w @ g(m + s * x) / w.sum()))
        out[name] = dict(exact=float(exact), said=np.round(row, 6).tolist())
    return dict(mean=m, sd=s, cases=out)


if __name__ == "__main__":
    p, buoy, _ = settings()
    at, said, _ = buoys(START, END)
    field, read, rng = (
        ask_buoys(p, at, said, buoy),
        altimeters(START, END),
        np.random.default_rng(SEED),
    )
    some, rows = rng.choice(len(read.speed), READINGS, replace=False), []
    for K in LENGTHS:
        D, gaussians = 2 * K, []
        for n in some:
            ends = read.where[n]
            x = jnp.asarray(
                track(
                    ends.mean(0),
                    (ends[-1] - ends[0]) / np.linalg.norm((ends[-1] - ends[0])[:2]),
                    K,
                )
            )
            cov = np.zeros((K, 2, K, 2))
            for c in range(2):
                cov[:, c, :, c] = np.asarray(
                    field.cov(x, x)[c] + squalls(jnp.asarray(p[c]), x, x)
                )
            gaussians.append(
                (
                    np.asarray(field.mean(x)).ravel(),
                    np.linalg.cholesky(cov.reshape(D, D) + 1e-9 * np.eye(D)),
                )
            )
        mean, root = (jnp.asarray(np.array(v)) for v in zip(*gaussians, strict=True))
        exact, sd, error = jax.lax.map(
            lambda a: truth(*a),
            (mean, root, jax.random.split(jax.random.key(K), READINGS)),
        )
        rules = dict(cubature=cubature(D), unscented=unscented(D), fifth=fifth(D))
        rules |= {f"hermite_{q}": hermite(D, q) for q in (3, 5, 10, 20) if q**D <= MOST}
        # the slope at the mean, and the same number of random draws as the fifth-order rule has points
        rules["one"] = np.zeros((1, D)), np.ones(1)
        for name, rule in rules.items():
            rule = tuple(jnp.asarray(v) for v in rule)
            m, s = jax.lax.map(lambda a, rule=rule: by_rule(rule, *a), (mean, root))
            rows.append(
                dict(
                    D=D,
                    rule=name,
                    points=len(rule[1]),
                    smallest=round(float(rule[1].min()), 4),
                    mean=float(f"{float(jnp.sqrt(((m - exact) ** 2).mean())):.3g}"),
                    sd=float(f"{float(jnp.sqrt(((s - sd) ** 2).mean())):.3g}"),
                )
            )
        rows.append(
            dict(
                D=D,
                rule="random",
                points=2 * D * D + 1,
                smallest=0.0,
                mean=round(float(jnp.sqrt((sd**2).mean() / (2 * D * D + 1))), 4),
                sd=0.0,
            )
        )
        print(
            [(r["rule"], r["points"], r["mean"], r["sd"]) for r in rows if r["D"] == D],
            "truth ±",
            float(error.max()),
            "sd",
            float(sd.mean()),
            flush=True,
        )
    (HERE / "fits/rules.json").write_text(
        json.dumps(dict(rows=rows, line=line(), readings=READINGS), indent=1)
    )
