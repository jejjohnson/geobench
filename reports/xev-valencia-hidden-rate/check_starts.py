"""Checks of the latent ODE of tutorial 17.4.

The sum over the starts against drawn starts, the solver against one with many more steps,
the made years against their number of events, and the bound of an encoder. Run by hand, a minute."""

import diffrax
import jax
import jax.numpy as jnp
import numpy as np
from starts import (
    CONFIG,
    DAYS,
    TIMES,
    Year,
    bound,
    for_all_starts,
    log_likes,
    made,
    seasons,
)


waves, rng = seasons(), np.random.default_rng(0)
counts, rate = made(rng, 4000, 50)
print("events a year", counts.sum(1).mean(), rate.sum(1).mean())
assert abs(counts.sum(1).mean() / rate.sum(1).mean() - 1) < 0.02

# one year: the rule, and twenty thousand drawn starts
year = Year(jax.random.key(1), "ode", np.log(50 / DAYS))
there, one = np.ones((1, DAYS), bool), counts[:1]
starts, log_rate, log_weights = for_all_starts(year, waves, 41, 4.0)
each = log_likes(log_rate, one, there, False).sum((1, 2)) + log_weights
exact = float(jax.nn.logsumexp(each))
drawn = jnp.asarray(rng.normal(size=(20_000, 2)))
some = log_likes(year.log_rate(drawn, waves), one, there, False).sum((1, 2))
made_up = float(jax.nn.logsumexp(some) - np.log(len(drawn)))
print("all starts", exact, "drawn", made_up)
assert abs(exact - made_up) < 0.1


# the solver
def slope(t, z, _):
    turn = 2 * jnp.pi * t
    return year.field(jnp.array([*z, jnp.cos(turn), jnp.sin(turn)]))


start = jnp.array([1.0, -0.5])
fine = diffrax.diffeqsolve(
    diffrax.ODETerm(slope),
    diffrax.Tsit5(),
    0.0,
    1.0,
    1 / 2000,
    start,
    saveat=diffrax.SaveAt(ts=jnp.asarray(TIMES)),
).ys
off = float(np.abs(np.asarray(year.path(start) - fine)).max())
print("largest error of the solver", off, "with", CONFIG["steps"], "steps")
assert off < 1e-3

# the bound is below the sum, and close to it with the right mean and spread
weight = np.exp(each - exact)
mean = weight @ starts
log_s = 0.5 * np.log(weight @ (starts - mean) ** 2)
good = float(bound(year, waves, jnp.asarray(one[0]), mean, log_s))
bad = float(bound(year, waves, jnp.asarray(one[0]), mean + 1, log_s))
print("bounds", bad, good, exact)
assert bad < good <= exact + 1e-3 and exact - good < 0.5
print("all good")
