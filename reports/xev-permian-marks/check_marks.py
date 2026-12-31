"""Checks of chapter 19: each law by a second way, on the same plumes. Run by hand, a minute."""

import json
import time

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import numpyro.distributions as dist
from fit_marks import alike_levels
from flows import flow_laws, fresh, mixture_logp, simple_laws
from plumes import HERE, flights_of, windy_flights
from pyrox_xtreme.point_processes import constant_mark_distribution
from pyrox_xtreme.point_processes.operators import (
    HomogeneousPoissonProcess,
    MarkedTemporalPointProcess,
)
from scipy import optimize, stats


jax.config.update("jax_enable_x64", True)
fit = json.loads((HERE / "fits/marks.json").read_text())
moved = json.loads((HERE / "fits/moving_marks.json").read_text())
plumes, strips = flights_of("2019")
rate, hour = plumes.rate.to_numpy(), plumes.hour.to_numpy()
hours = strips.hours.sum()

# the clock: every plume is inside its strip, and the hours of the flights add up
assert (np.diff(hour) >= 0).all()
assert np.isclose(hours, fit["hours"])

# the split: pyrox-xtreme's sum is the pace's half and the sizes' half, each by hand
pace, mu, sd = 20.0, 5.9, 0.9
process = MarkedTemporalPointProcess(
    ground=HomogeneousPoissonProcess(jnp.array(pace), hours),
    mark_distribution_fn=constant_mark_distribution(dist.LogNormal(mu, sd)),
    history_at_each_event=False,
)
mask = jnp.ones(len(rate), bool)
both = process.log_prob(jnp.asarray(hour), mask, jnp.asarray(rate))
when = len(rate) * np.log(pace) - pace * hours
how_large = stats.lognorm.logpdf(rate, sd, scale=np.exp(mu)).sum()
print("the split", float(both), when + how_large)
assert np.isclose(both, when + how_large)

# the sum of an hour: 20,000 made records of the whole campaign against the formula
rng = np.random.default_rng(0)
many = rng.poisson(fit["pace"] * hours, 20_000)
sums = np.array([rng.choice(rate, n).sum() for n in many]) / hours
print("the spread of a sum", sums.std(), fit["total_poisson"])
assert np.isclose(sums.std(), fit["total_poisson"], rtol=0.03)

# levels that differ between flights: on made flights the fit gives back what went in
flight = plumes.flight_id.to_numpy()
back = []
for _ in range(50):
    level = rng.normal(6.0, 0.5, flight.max() + 1)
    back.append(alike_levels(rng.normal(level[flight], 0.8), flight))
print("made with 6.0, 0.8, 0.5:", np.mean(back, 0))
assert np.allclose(np.mean(back, 0), [6.0, 0.8, 0.5], atol=0.03)

# the slope with the wind: the same model by maximum likelihood, with whole covariances
spring, _ = windy_flights()
logs, wind = np.log(spring.rate.to_numpy()), np.log(spring.wind.to_numpy())
group = spring.flight_id.to_numpy()


def loss(q):
    out = 0.0
    for j in np.unique(group):
        b = group == j
        cover = np.exp(2 * q[2]) * np.eye(b.sum()) + np.exp(2 * q[3])
        mean = q[0] + q[1] * (wind[b] - wind.mean())
        out -= stats.multivariate_normal.logpdf(logs[b], mean, cover)
    return out


best = optimize.minimize(loss, [5.3, 0.6, -0.2, -2.0], method="Nelder-Mead").x
print("slope with the wind", best[1], moved["fits"]["wind"]["slope"][0])
assert abs(best[1] - moved["fits"]["wind"]["slope"][0][1]) < 0.03

# the share of the leaks that is seen: made leaks against the formula
q = {k: v[1] for k, v in moved["seen"].items() if k not in ("share", "median")}
leaks = rng.normal(q["mu"], np.exp(q["log_sd"]), 1_000_000)
line = q["log_half"] + np.log(4.0) + np.exp(q["log_blur"]) * rng.normal(size=len(leaks))
seen = leaks > line
print("seen at 4 m/s", seen.mean(), moved["seen"]["share"][1])
assert abs(seen.mean() - moved["seen"]["share"][1][1]) < 0.02
assert abs(np.median(np.exp(leaks[seen])) / moved["seen"]["median"][1][1] - 1) < 0.03

# the laws of 19.3 are densities: each adds up to one
params, static = fresh(jax.random.key(1), 2)
flow = eqx.combine(params, static)
axis = jnp.linspace(-14, 14, 561)
square = jnp.stack(jnp.meshgrid(axis, axis), -1).reshape(-1, 2)
whole = float(jnp.exp(flow.log_prob(square)).sum() * (axis[1] - axis[0]) ** 2)
some = jnp.r_[jax.random.normal(jax.random.key(2), (300, 2)), square]
use = jnp.r_[jnp.ones(300), jnp.zeros(len(square))]
mixture = jnp.exp(mixture_logp(some, use, jax.random.key(3), 4))[300:]
print(
    "the flow and the mixture add up to",
    whole,
    float(mixture.sum() * (axis[1] - axis[0]) ** 2),
)
assert abs(whole - 1) < 0.01
assert abs(float(mixture.sum() * (axis[1] - axis[0]) ** 2) - 1) < 0.01

# how long the two laws take for the pair: fifteen fits each, with the time to compile
jax.config.update("jax_enable_x64", False)
marks = np.log(spring[["mass", "length"]].to_numpy())
x = jnp.asarray((marks - marks.mean(0)) / marks.std(0), jnp.float32)
aside = rng.random((15, len(x))) < 0.15
data = (
    x,
    jnp.asarray(~aside, jnp.float32),
    jnp.asarray(aside, jnp.float32),
    jax.random.split(jax.random.key(4), 15),
)
clock = [time.perf_counter()]
jax.block_until_ready(simple_laws(*data, (1, 2, 4, 6, 8)))
clock.append(time.perf_counter())
jax.block_until_ready(flow_laws(*data)[2])
clock.append(time.perf_counter())
print("seconds for the mixture and for the flow", np.diff(clock).round(1))
