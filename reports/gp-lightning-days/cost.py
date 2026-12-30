"""Seconds for one round (regression, middles and error bars) in the three forms, on one core and on compiled code.

pixi run dvc repro reports/gp-lightning-days/dvc.yaml:cost
"""

import json

import gaussx_infer as gi
import jax
import jax.numpy as jnp
import lineax as lx
import numpy as np
import pyrox_lgm as lgm
import pyrox_ssm as ps
from kernellib.functional import matern_kernel
from model import HERE, SPACING, at_the_pads, record

from geobench.tutorials.runs import median_seconds
from geobench.tutorials.settings import read_settings


CONFIG = read_settings(__file__)


y, _ = at_the_pads(record())
SITE = CONFIG[
    "site"
]  # the precision of every site; the cost of a round doesn't depend on it


def seconds(go, *a):
    go = jax.jit(go)
    return median_seconds(lambda: jax.block_until_ready(go(*a)), at_least=2.0)


def dense(n):
    times, info = jnp.arange(n, dtype=float), jnp.asarray(y[:n] - 0.5)

    def one_round(info):
        cov = matern_kernel(times[:, None], times[:, None], 1.0, 2.0, 1.5)
        seat = gi.site_posterior(
            jnp.zeros(n),
            lx.MatrixLinearOperator(cov, lx.positive_semidefinite_tag),
            info,
            jnp.full(n, SITE),
        )
        return seat.mean, seat.variance()

    return seconds(one_round, info)


def chain(n):
    prior, z = (
        ps.MarkovGPPrior(ps.MaternSDE(1.0, 2.0, order=1), jnp.arange(n, dtype=float)),
        jnp.asarray((y[:n] - 0.5) / SITE),
    )

    def one_round(z):
        r = prior.condition(z, jnp.asarray(1 / SITE))
        return r.smoothed_means, r.smoothed_covs

    return seconds(one_round, z)


def sparse_chain(n):
    prior = lgm.LGMPrior(
        (
            lgm.MarkovGP(
                ps.MaternSDE(1.0, 1.0, order=1), jnp.arange(n, dtype=float), name="t"
            ),
        )
    )
    return sparse(
        prior, {"t.range_sigma": jnp.array([4.0, 1.0])}, dict(t=np.arange(n)), n
    )


def sparse_map(side):
    prior = lgm.LGMPrior((lgm.SPDE(grid=(side, side), spacing=SPACING, name="t"),))
    where = (
        np.stack(
            np.meshgrid(np.arange(side), np.arange(side), indexing="ij"), -1
        ).reshape(-1, 2)
        * SPACING
    )
    return sparse(
        prior,
        {"t.range_sigma": jnp.array([400.0, 1.0])},
        dict(t=where.astype(float)),
        side * side,
    )


def sparse(prior, theta, table, n):
    A = prior.projector(table)

    def one_round(z):
        r = prior.condition(theta, table | dict(y=z), 1 / SITE, projector=A)
        return r.predict_latent()

    return seconds(one_round, jnp.asarray(np.resize(y - 0.5, n) / SITE))


if __name__ == "__main__":
    rows = []
    for name, go, sizes in (
        ("dense", dense, (250, 500, 1000, 2000, 4000)),
        ("chain", chain, (250, 1000, 4000, 14245)),
        ("sparse chain", sparse_chain, (250, 1000, 4000, 14245)),
        ("sparse map", sparse_map, (16, 24, 32, 46, 64, 90)),
    ):
        for n in sizes:
            rows.append(dict(form=name, n=n * n if "map" in name else n, seconds=go(n)))
            print(rows[-1], flush=True)
    (HERE / "fits/cost.json").write_text(json.dumps(rows, indent=1) + "\n")
