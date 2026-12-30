"""Checks of the rules against slow ways to get the same numbers, and of the GP against pyrox. Run by hand."""

import jax.numpy as jnp
import kernellib as kl
import numpy as np
from judge import judge, settings
from pyrox_gp import GPPrior
from reef import (
    NOISE,
    covariance,
    doubt,
    for_cells,
    greedy,
    information,
    load,
    rest,
    variance,
    weights,
)


sea, s, rng = load(), settings(), np.random.default_rng(0)
some = rng.choice(len(sea["x"]), 60, replace=False)
x, maps = sea["x"][some], sea["warmer"][~sea["learned"]][:, some]
C, target = np.asarray(covariance(s, x)), np.arange(60) < 20

# mean and variance, against pyrox
chosen = greedy(C, 6, for_cells(target))
prior = GPPrior(
    kl.Matern(nu=0.5, lengthscale=s["length"], variance=s["size"] ** 2),
    jnp.asarray(x[chosen]),
    jitter=0.0,
)
theirs = prior.condition(jnp.asarray(maps[0, chosen]), jnp.asarray(NOISE**2))
assert (
    abs(
        theirs.predict_mean(jnp.asarray(x)) - weights(C, chosen) @ maps[0, chosen]
    ).max()
    < 1e-4
)
assert abs(theirs.predict_var(jnp.asarray(x)) - variance(C, chosen)).max() < 1e-4
print("the GP is pyrox's")

# each greedy step, against trying every cell
for rule, value in (
    (doubt, lambda S: information(C, S)),
    (for_cells(target), lambda S: -variance(C, S)[target].sum()),
):
    S = []
    for i in greedy(C, 5, rule):
        assert i == max(set(range(60)) - set(S), key=lambda c: value([*S, c]))
        S.append(i)
print("the greedy steps are the best ones")


# mutual information with the cells that have no thermometer: H(S) - H(S | rest)
def shared(S):
    noisy, free = C + NOISE**2 * np.eye(60), np.setdiff1d(np.arange(60), S)
    det = lambda a: np.linalg.slogdet(noisy[np.ix_(a, a)])[1]
    return 0.5 * (det(S) + det(free) - np.linalg.slogdet(noisy)[1])


S = []
for i in greedy(C, 5, rest):
    assert i == max(set(range(60)) - set(S), key=lambda c: shared([*S, c]))
    S.append(i)
print("mutual information is what it says")

# the error with the noise computed, against drawn noise
drawn = maps + NOISE * rng.normal(size=(4000, *maps.shape))
off = drawn[..., chosen] @ weights(C, chosen).T - maps
told = judge(C, chosen, maps, target)
inside = (
    np.abs(off[..., target]) < 1.6449 * np.sqrt(variance(C, chosen)[target])
).mean()
assert (
    abs(np.sqrt((off[..., target] ** 2).mean()) - told["reef"]) < 1e-3
    and abs(np.sqrt((off[..., target].mean(-1) ** 2).mean()) - told["mean"]) < 1e-3
    and abs(inside - told["inside"]) < 2e-3
)
print("all good")
