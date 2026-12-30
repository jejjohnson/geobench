"""Checks of the readers of tutorial 17.5.

The power law against tutorial 16.2's likelihood, the integral of a network against a fine sum,
and made catalogues against the number of quakes that a branching process expects. Run by hand, a minute."""

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
from quakes import DAYS, SEEN, best, log_likelihood
from readers import CONFIG, KINDS, integral, log_prob, made, rate_at


jax.config.update("jax_enable_x64", True)
from fit_history import catalogue, italy  # noqa: E402


# the power law without magnitudes is the one of 16.2, up to its sum of exponentials
times, sizes = italy()
q = best("power", np.asarray(times), SEEN)
power = KINDS["power"](None, False)
power = eqx.tree_at(lambda p: p.q, power, jnp.array([*np.log(q), 0.0]))
pairs = float(log_likelihood("power", q, np.asarray(times), 0, DAYS))
ours = float(log_prob(power, times, sizes, DAYS))
print("power law", ours, pairs)
assert abs(ours - pairs) < 0.5

# a network's integral over a gap, and the rate from the whole list
net = KINDS["net"](jax.random.key(0), True)
state = net.update(net.start(), 0.3, 1.2)
for gap in (1e-4, 0.01, 1.0, 40.0):
    edges = np.r_[0, np.geomspace(1e-7, gap, 200_001)]
    rate = np.asarray(net.rate(state, jnp.asarray((edges[1:] + edges[:-1]) / 2)))
    fine = (rate * np.diff(edges)).sum()
    quick = float(integral(net, CONFIG["nodes"])(state, jnp.array([gap]))[0])
    print("gap", gap, quick, fine)
    assert abs(quick / fine - 1) < 0.01
one = rate_at(net, jnp.array([0.5]), jnp.zeros(1), jnp.array([1.2]))
again = net.rate(net.update(net.start(), 0.0, 1.2), jnp.array([0.5]))
assert np.allclose(one, again)

# quakes a day of made catalogues: the background over one minus the children, when all have time to come
m = CONFIG["made"] | dict(theta=2.0)
children = m["n"] / (1 - m["slope"] * m["size"])
rng = np.random.default_rng(0)
many = np.mean([len(made(rng, m, 1000.0)[0]) for _ in range(200)]) / 1000
print("quakes a day", many, m["base"] / (1 - children))
assert abs(many * (1 - children) / m["base"] - 1) < 0.1
assert len(catalogue(80, 1)[0]) == len(catalogue(80, 1)[1])
print("all good")
