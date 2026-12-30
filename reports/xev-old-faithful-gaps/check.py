"""pyrox-xtreme's renewal process against the fits: its likelihood, and its posterior under NUTS. Run by hand."""

import json

import jax
import jax.numpy as jnp
import numpy as np
import numpyro
import numpyro.distributions as dist
from gaps import CONFIG as KEPT, HERE, around, eruptions, law_of
from numpyro.infer import MCMC, NUTS
from pyrox_xtreme.point_processes.operators import (
    HomogeneousPoissonProcess,
    RenewalProcess,
)

from geobench.tutorials.settings import read_settings


CONFIG = read_settings(__file__)
fit = json.loads((HERE / "fits/fit.json").read_text())["laws"]
gap = jnp.asarray(eruptions().gap.to_numpy())
times, mask = jnp.cumsum(gap), jnp.ones(len(gap), bool)

# the package's likelihood is the sum over the gaps, for a record that ends with an event
for name in ("exponential", "weibull", "gamma", "lognormal", "two"):
    p = {k: jnp.asarray(v[0]) for k, v in fit[name]["draws"].items()}
    law = law_of(name, p, False)
    whole = float(RenewalProcess(law, times[-1]).log_prob(times, mask))
    summed = float(law.log_prob(gap).sum())
    print(name, round(whole, 2), round(summed, 2))
    assert abs(whole - summed) < CONFIG["near"]
rate = 1 / fit["exponential"]["draws"]["gap"][0]
poisson = float(HomogeneousPoissonProcess(rate, times[-1]).log_prob(len(times)))
renewal = RenewalProcess(dist.Exponential(rate), times[-1]).log_prob(times, mask)
print("Poisson", round(poisson, 2), "renewal", round(float(renewal), 2))
assert abs(poisson - float(renewal)) < CONFIG["near"]


def model(window):
    p = {k: around(k, KEPT["prior"][k]) for k in ("gap", "shape")}
    process = RenewalProcess(law_of("gamma", p, False), window)
    numpyro.factor("eruptions", process.log_prob(times, mask))


# with a window that ends at the last event the gradient is not a number, and the chain gets lost
want = fit["gamma"]["draws"]["gap"][0]
for after in (0.0, CONFIG["after"]):
    run = MCMC(
        NUTS(model),
        num_warmup=CONFIG["warmup"],
        num_samples=CONFIG["draws"],
        progress_bar=False,
    )
    key = jax.random.PRNGKey(CONFIG["seed"])
    run.run(key, times[-1] + after, extra_fields=("diverging",))
    found = float(np.median(np.asarray(run.get_samples()["gap"])))
    lost = float(np.asarray(run.get_extra_fields()["diverging"]).mean())
    print(
        f"window {after} minutes later: {found:.2f} of {want:.2f}, {lost:.0%} diverge"
    )
assert abs(found - want) < CONFIG["close"]
