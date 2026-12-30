"""Checks of the fit against pyrox-xtreme's own process: its likelihood under NUTS, and its sampler. Run by hand."""

import json

import jax
import jax.numpy as jnp
import numpy as np
import numpyro
import numpyro.distributions as dist
from numpyro.infer import MCMC, NUTS
from pyrox_xtreme.point_processes.operators import InhomogeneousPoissonProcess
from season import CONFIG as KEPT
from season import HERE, YEARS, phase_of, storms, waves

from geobench.tutorials.settings import read_settings


CONFIG = read_settings(__file__)
WINDOWS = read_settings(HERE / "fit.py")["windows"]
MANY, PRIOR = KEPT["waves"], KEPT["prior"]
fit = json.loads((HERE / "fits/fit.json").read_text())
table = storms()
times = jnp.asarray(table.year.to_numpy() - KEPT["years"][0] + table.phase.to_numpy())


def process_of(beta, years):
    points = round(years * CONFIG["per_year"]) + 1
    return InhomogeneousPoissonProcess(
        lambda t: waves(t, MANY) @ beta,
        float(years),
        # no wave is larger than its coefficient
        lambda_max=jnp.exp(beta[0] + jnp.abs(beta[1:]).sum()),
        n_integration_points=points,
    )


def model():
    level = numpyro.sample("level", dist.Normal(PRIOR["level"], PRIOR["reach"]))
    wave = numpyro.sample(
        "wave", dist.Normal(0, PRIOR["wave"]).expand([2 * MANY]).to_event(1)
    )
    beta = numpyro.deterministic("beta", jnp.concatenate([level[None], wave]))
    numpyro.factor(
        "storms", process_of(beta, YEARS).log_prob(times, jnp.ones(len(times), bool))
    )


run = MCMC(
    NUTS(model),
    num_warmup=CONFIG["warmup"],
    num_samples=CONFIG["draws"],
    num_chains=CONFIG["chains"],
    chain_method="vectorized",
    progress_bar=False,
)
run.run(jax.random.PRNGKey(CONFIG["seed"]))
found = np.asarray(run.get_samples()["beta"])
for name, got, want in (
    ("mean", found.mean(0), fit["nuts"]["mean"]),
    ("sd", found.std(0), fit["nuts"]["sd"]),
    ("sd of the normal law", np.array(fit["sd"]), fit["nuts"]["sd"]),
):
    print(name, got.round(3), np.round(want, 3))
    assert np.allclose(got, want, atol=CONFIG["near"])

# single years from the package's sampler: how many have a storm in a window
year = process_of(jnp.array(fit["beta"]), 1)
keys = jax.random.split(jax.random.PRNGKey(CONFIG["seed"] + 1), CONFIG["records"])
drawn, mask, _ = jax.vmap(lambda k: year.sample(k, CONFIG["most"]))(keys)
for name, (date, days) in WINDOWS.items():
    inside = mask & ((drawn - phase_of(date)) % 1 < days / 365)
    share, chance = float(inside.any(1).mean()), fit["chances"][name]["waves"][0]
    print(name, "sampler", round(share, 3), "integral", round(chance, 3))
    assert abs(share - chance) < CONFIG["close"]

# the package's integral on few points, which depends on the dates that they fall on
for points in CONFIG["points"]:
    beta = jnp.array(fit["nuts"]["mean"])
    few = InhomogeneousPoissonProcess(
        lambda t, beta=beta: waves(t, MANY) @ beta,
        float(YEARS),
        n_integration_points=points,
    )
    print(
        points,
        "points:",
        round(float(few.effective_integrated_intensity()), 1),
        "storms",
    )
