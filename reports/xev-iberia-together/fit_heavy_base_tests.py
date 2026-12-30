"""What four flows say beyond a long record, in tutorial 14.6: 20,000 values from a law that we know, and the same spline on four bases.

pixi run dvc repro reports/xev-iberia-together/dvc.yaml:fit_heavy_base_tests
"""

import json

import jax
import jax.numpy as jnp
import numpy as np
from fit_heavy_base import BASES, END, beyond, flow, level, parts
from scipy.optimize import minimize
from scipy.stats import genpareto
from together import HERE

from geobench.tutorials.settings import read_settings


CONFIG = read_settings(__file__)


def long_record():
    """The four flows on many values from a known law, by maximum likelihood: the body agrees, and the tail is the base's."""
    law = genpareto(CONFIG["shape"], scale=1.0)
    y = law.rvs(CONFIG["values"], random_state=np.random.default_rng(CONFIG["seed"]))
    spline = parts(CONFIG["knots"])
    chance = np.geomspace(1, CONFIG["rarest"], CONFIG["chances"])
    out = dict(
        chance=chance.tolist(), truth=law.isf(chance).tolist(), largest=float(y.max())
    )

    for name in BASES:

        def loss(v):
            f = flow(name, v[2:], jnp.exp(v[0]), v[1], spline)
            ld = f.log_prob(jnp.asarray(y))
            return -ld.mean()

        slope = jax.jit(jax.value_and_grad(loss))
        v = minimize(
            lambda v: tuple(np.asarray(o) for o in slope(v)),
            np.r_[
                np.log(CONFIG["start"]["scale"]),
                CONFIG["start"]["shape"],
                np.zeros(len(spline[0]) - 1),
            ],
            jac=True,
            method="L-BFGS-B",
        )
        p = dict(bend=v.x[None, 2:], scale=np.exp(v.x[:1]), shape=v.x[1:2])
        x = np.geomspace(*CONFIG["grid"])
        tail = np.asarray(
            beyond(
                name, {k: jnp.asarray(q) for k, q in p.items()}, jnp.asarray(x), spline
            )
        )
        out[name] = dict(
            level=level(x, tail, chance)[0].tolist(),
            score=float(-v.fun),
            shape=float(v.x[1]),
            ends=float(END * np.exp(v.x[0])),
        )
        print(
            name,
            v.success,
            out[name]["score"],
            out[name]["shape"],
            out[name]["ends"],
            np.round(out[name]["level"][::11], 1),
        )
    print("truth", law.logpdf(y).mean(), np.round(out["truth"][::11], 1))
    return out


if __name__ == "__main__":
    (HERE / "fits/heavy_base_tests.json").write_text(json.dumps(long_record()))
