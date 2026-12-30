"""Checks of the fit against pyrox-xtreme's own process, with one time for each low instead of one count a month. Run by hand."""

import json

import jax
import jax.numpy as jnp
import numpy as np
import numpyro
import numpyro.distributions as dist
from lows import CONFIG as KEPT
from lows import HERE, MONTHS, by_month, columns, fixes, months, passes
from numpyro.infer import MCMC, NUTS
from pyrox_xtreme.point_processes.operators import (
    InhomogeneousPoissonProcess,
    PiecewiseConstantLogIntensity,
)

from geobench.tutorials.settings import read_settings


CONFIG = read_settings(__file__)
PRIOR = KEPT["prior"]
fit = json.loads((HERE / "fits/fit.json").read_text())
table, rows = months(), fixes()
x = jnp.asarray(columns(table, ["nao"]))
edges = jnp.arange(len(table) + 1.0)  # the clock counts winter months


def times_of(events):
    """When each low passed, in winter months since the first one."""
    period = events.time.dt.to_period("M")
    within = (events.time - period.dt.start_time) / (
        period.dt.end_time - period.dt.start_time
    )
    return jnp.asarray(table.index.get_indexer(period) + within.to_numpy())


def model(times):
    level = numpyro.sample(
        "level",
        dist.Normal(PRIOR["level"], PRIOR["reach"]).expand([len(MONTHS)]).to_event(1),
    )
    effect = numpyro.sample("effect", dist.Normal(0, PRIOR["effect"]))
    beta = numpyro.deterministic("beta", jnp.append(level, effect))
    rate = PiecewiseConstantLogIntensity(edges, log_rates=x @ beta)
    process = InhomogeneousPoissonProcess(rate, float(len(table)))
    numpyro.factor("lows", process.log_prob(times, jnp.ones(len(times), bool)))


for name, place in KEPT["places"].items():
    events = passes(rows, place)
    events = events[events.time.dt.to_period("M").isin(table.index)]
    assert len(events) == by_month(events, table).sum()
    run = MCMC(
        NUTS(model),
        num_warmup=CONFIG["warmup"],
        num_samples=CONFIG["draws"],
        num_chains=CONFIG["chains"],
        chain_method="vectorized",
        progress_bar=False,
    )
    run.run(jax.random.PRNGKey(CONFIG["seed"]), times_of(events))
    got = np.asarray(run.get_samples()["beta"]).mean(0)
    want = np.array(fit["places"][name]["coefficients"]["mean"])
    print(name, len(events), "lows", got.round(3), want.round(3))
    assert np.allclose(got, want, atol=CONFIG["near"])
