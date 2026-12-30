"""Checks of the regimes of tutorial 17.3.

A few days against made switches in continuous time,
the sum over every path of the states, and the chain of pyrox-xtreme. Run by hand, half a minute."""

from itertools import pairwise, product

import jax.numpy as jnp
import numpy as np
from pyrox_xtreme.point_processes.operators import MarkovModulatedPoisson
from regimes import data, forward, of_a_day, switched_on


rng = np.random.default_rng(0)
waves = data()[0]
low, high, up, down = 0.02, 0.8, 0.15, 0.7
beta = np.array([0.4, -0.3, -0.6, -0.4, 0.1, 0.2])
moves = jnp.array([[0.0, up], [down, 0.0]])
numbers = jnp.array([low, high]), jnp.asarray(beta), moves
wet, day = np.array([0, 1, 0, 0, 1], bool), np.full(5, 280)
there = np.array([True, True, True, False, True])
args = numbers, "up", waves, day, wet, there
log_p = float(forward(*args)[0].sum())

# made switches, all in steps of a thousandth of a day
many, step = 200_000, 1000
rise = up * np.exp(waves[280] @ beta)
on = rng.random(many) < 0.5
right, lit = np.ones(many, bool), np.zeros((5, many), bool)
for d in range(5):
    hit = np.zeros(many, bool)
    lit[d] = on
    for _ in range(step):
        hit |= rng.random(many) < np.where(on, high, low) / step
        on ^= rng.random(many) < np.where(on, down, rise) / step
        lit[d] |= on
    right &= (hit == wet[d]) | ~there[d]
print("five days", np.exp(log_p), right.mean(), "±", np.sqrt(right.mean() / many))
assert abs(right.mean() - np.exp(log_p)) < 5 * np.sqrt(right.mean() / many)
back = np.asarray(switched_on(*args))
print("on, given all days", back.round(3), lit[:, right].mean(1).round(3))
assert np.allclose(back, lit[:, right].mean(1), atol=0.02)

# the sum over every path of the states at the ends of the days
every, dry = (np.asarray(v)[280] for v in of_a_day(numbers, "up", waves))
steps = [
    np.where(w, every - dry, dry) if t else every
    for w, t in zip(wet, there, strict=True)
]
total = sum(
    0.5 * np.prod([m[a, b] for m, (a, b) in zip(steps, pairwise(path), strict=True)])
    for path in product((0, 1), repeat=6)
)
print("every path", np.log(total), log_p)
assert abs(np.log(total) - log_p) < 1e-6

# without events when it's off, 30 dry days are those of pyrox-xtreme
source = MarkovModulatedPoisson(up, down, high, 30.0)
silent = jnp.array([0.0, high]), jnp.zeros(6), moves
ours = forward(silent, "up", waves, np.arange(30), np.zeros(30), np.ones(30, bool))[0]
theirs = float(source.log_prob_no_event(jnp.array([0.5, 0.5]), 30.0))
print("30 dry days", float(ours.sum()), theirs)
assert abs(float(ours.sum()) - theirs) < 1e-4
print("all good")
