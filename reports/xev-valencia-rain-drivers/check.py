"""Checks of the fits of tutorial 16.4 against a plain loop and a chain. Run by hand."""

import json

import jax
import jax.numpy as jnp
import numpy as np
import numpyro
import numpyro.distributions as dist
from numpyro.infer import MCMC, NUTS
from rain import (
    CONFIG,
    HERE,
    closeness,
    daily_rain,
    design,
    fit,
    left_over,
    log_chances,
    lows,
    widths,
)


saved = json.loads((HERE / "fits/fit.json").read_text())
rain, place = daily_rain(), saved["place"]
days, there = rain.index, rain.notna().to_numpy()
wet = (rain.fillna(0).to_numpy() >= CONFIG["wet"]).astype(float)

# the recursion is the sum over all wet days before
some = wet[:400]
sums = [sum(0.3 ** (d - k - 1) * some[k] for k in range(d)) for d in range(len(some))]
assert np.allclose(left_over(jnp.asarray(some), 0.3), sums)

# a low that is right at the place has closeness 1, and one that is a width away e^(−1/2)
rows = lows().iloc[:1]
assert np.isclose(
    closeness(rows, rows.day, rows.lat.item(), rows.lon.item(), 400)[0], 1
)
north = rows.lat.item() + np.degrees(400 / 6371)
away = closeness(rows, rows.day, north, rows.lon.item(), 400)[0]
assert np.isclose(away, np.exp(-0.5), rtol=1e-3)

# a chain gives the same ranges as the normal law around the peak
near = closeness(lows(), days, place["lat"], place["lon"], place["width"])
x = design("low", days, near)


def model():
    prior = widths("low")
    middle = np.append(np.log(CONFIG["prior"]["level"][0]), np.zeros(len(prior) - 1))
    beta = numpyro.sample("beta", dist.Normal(middle, prior).to_event(1))
    n = numpyro.sample("n", dist.Uniform(0, 1))
    r = numpyro.sample("r", dist.Uniform(0, 1))
    rate = jnp.exp(x @ beta) + n * (1 - r) * left_over(jnp.asarray(wet), r)
    numpyro.factor("days", jnp.where(there, log_chances(rate, wet), 0.0).sum())


chain = MCMC(NUTS(model), num_warmup=300, num_samples=700, progress_bar=False)
chain.run(jax.random.key(0))
kept = chain.get_samples()
betas, ratios = fit("low", x, wet, there).draws(4000, np.random.default_rng(0))
pairs = {
    "n": (kept["n"], ratios[:, 0]),
    "r": (kept["r"], ratios[:, 1]),
    "low": (kept["beta"][:, -1], betas[:, -1]),
}
for name, (theirs, ours) in pairs.items():
    a, b = (np.quantile(v, [0.05, 0.5, 0.95]) for v in (theirs, ours))
    print(name, a.round(3), b.round(3))
    assert (abs(a - b) < 0.4 * np.std(ours)).all()
print("all good")
