"""The wet days of València under a rate that jumps between a few values: a Markov-modulated Poisson process seen once a day, as wet or dry.

A chain moves between the states at any time of the day. Over a day its moves are exp(G), and those without an event are exp(G − Λ). So a dry day multiplies the chances of the states by exp(G − Λ), and a wet one by the difference of the two. Nothing is approximated.
"""

from functools import partial

import jax
import jax.numpy as jnp
import numpy as np
from hidden import record
from jax.scipy.linalg import expm
from rain import season
from scipy.optimize import minimize

from geobench.tutorials.settings import read_settings
from geobench.tutorials.weighted import weighted_draws


CONFIG = read_settings(__file__)
PRIOR = CONFIG["prior"]


def data():
    """The waves of each day of the year, the day of the year of each day, whether it's wet, whether it was measured, and whether it's hidden from the fits that are scored."""
    rain, wet, there, late = record()
    day = rain.index.dayofyear.to_numpy() - 1
    waves = season(rain.index)
    # every day of the year comes up in a leap year
    _, first = np.unique(day, return_index=True)
    return waves[first], day, wet, there, late


def numbers_of(states, q):
    """The event rate of each state from low to high, the waves of the season, and the rates of moving, a row for the state that is left."""
    rates = jnp.cumsum(jnp.exp(q[:states]))
    apart = ~np.eye(states, dtype=bool)
    moves = (
        jnp.zeros((states, states)).at[np.where(apart)].set(jnp.exp(q[states + 6 :]))
    )
    return rates, q[states : states + 6], moves


def of_a_day(numbers, where, waves):
    """For each day of the year, the moves of the chain over a day, and those without an event. The season is in the `rates` of all states, or in the moves `up` to a higher one."""
    rates, beta, moves = numbers
    up = np.triu(np.ones(moves.shape, bool), 1)

    def day(lift):
        g = moves * jnp.where(up, lift, 1.0) if where == "up" else moves
        g = g - jnp.diag(g.sum(1))
        r = rates * lift if where == "rates" else rates
        return expm(g), expm(g - jnp.diag(r))

    return jax.vmap(day)(jnp.exp(waves @ beta))


@partial(jax.jit, static_argnames=("where", "keep"))
def forward(numbers, where, waves, day, wet, there, keep=False):
    """For each day the log of the chance of what came, given the days before it, and the chance of a wet day. With `keep`, also the chances of the states at its end."""
    all_moves, dry_moves = of_a_day(numbers, where, waves)
    states = len(numbers[0])

    def step(now, seen):
        i, y, known = seen
        dry = now @ dry_moves[i]
        any_day = now @ all_moves[i]
        after = jnp.where(known, jnp.where(y > 0, any_day - dry, dry), any_day)
        total = after.sum()
        now = after / total
        out = jnp.log(total), 1 - dry.sum()
        return now, (*out, now) if keep else out

    first = jnp.ones(states) / states
    return jax.lax.scan(step, first, (day, jnp.asarray(wet, float), there))[1]


@partial(jax.jit, static_argnames="where")
def switched_on(numbers, where, waves, day, wet, there):
    """The chance that the chain was in a state above the lowest at some time of the day, given all days."""
    all_moves, dry_moves = of_a_day(numbers, where, waves)
    laws = forward(numbers, where, waves, day, wet, there, True)[2]
    states = len(numbers[0])
    before = jnp.concatenate([jnp.ones((1, states)) / states, laws[:-1]])
    lift = jnp.exp(waves @ numbers[1])
    leave = numbers[2][0].sum() * (lift if where == "up" else jnp.ones_like(lift))
    rate = numbers[0][0] * (lift if where == "rates" else jnp.ones_like(lift))

    def back(later, seen):
        i, y, known, now = seen
        dry = dry_moves[i]
        move = jnp.where(known, jnp.where(y > 0, all_moves[i] - dry, dry), all_moves[i])
        stays = jnp.where(y > 0, -jnp.expm1(-rate[i]), jnp.exp(-rate[i]))
        stays = jnp.exp(-leave[i]) * jnp.where(known, stays, 1.0)
        off = now[0] * stays * later[0] / (now @ move @ later)
        earlier = move @ later
        return earlier / earlier.sum(), 1 - off

    seen = day, jnp.asarray(wet, float), there, before
    return jax.lax.scan(back, jnp.ones(states), seen, reverse=True)[1]


def loss(q, states, where, waves, day, wet, counts):
    """−log posterior."""
    log_rates, moves = q[:states], q[states + 6 :]
    lost = 0.5 * ((log_rates[0] - PRIOR["low"][0]) / PRIOR["low"][1]) ** 2
    lost += 0.5 * (((log_rates[1:] - PRIOR["step"][0]) / PRIOR["step"][1]) ** 2).sum()
    lost += 0.5 * ((q[states : states + 6] / PRIOR["wave"]) ** 2).sum()
    lost += 0.5 * (((moves - PRIOR["move"][0]) / PRIOR["move"][1]) ** 2).sum()
    chances = forward(numbers_of(states, q), where, waves, day, wet, counts)[0]
    return lost - jnp.where(counts, chances, 0.0).sum()


def peak(states, where, waves, day, wet, counts):
    """The numbers at the peak of the posterior, the best of some starts, and the loss there as a function."""
    args = states, where, waves, day, wet, counts
    slopes = jax.jit(jax.value_and_grad(lambda q: loss(q, *args)))
    rng = np.random.default_rng(CONFIG["seed"])
    middle = [PRIOR["low"][0], *[PRIOR["step"][0]] * (states - 1), *[0.0] * 6]
    middle += [PRIOR["move"][0]] * (states * (states - 1))
    many = CONFIG["starts"]
    starts = middle + CONFIG["jitter"] * rng.normal(size=(many, len(middle)))
    found = [
        minimize(
            lambda q: [np.asarray(v) for v in slopes(q)],
            start,
            jac=True,
            method="L-BFGS-B",
        )
        for start in starts
    ]
    return min(found, key=lambda one: one.fun).x, lambda q: loss(q, *args)


def posterior(states, where, seen):
    """Weighted draws of the numbers that are searched, from the seen years or from all of them."""
    waves, day, wet, there, late = data()
    counts = there & ~late if seen else there
    top, lost = peak(states, where, waves, day, wet, counts)
    bend = np.asarray(jax.jit(jax.hessian(lost))(jnp.asarray(top)))
    value = jax.jit(lambda q: -jax.lax.map(lost, q, batch_size=16))
    draws, worth = weighted_draws(
        lambda q: np.asarray(value(jnp.asarray(q))),
        top,
        np.linalg.inv(bend),
        np.random.default_rng(CONFIG["seed"]),
        **CONFIG["draws"],
    )
    return dict(draws=draws, worth=worth, peak=top)


def made(numbers, where, waves, day, rng):
    """A made record: whether each day is wet. The chain is drawn day by day, with its state at the end of each."""
    all_moves, dry_moves = (np.asarray(v) for v in of_a_day(numbers, where, waves))
    out, state = np.zeros(len(day), bool), 0
    for d, i in enumerate(day):
        dry = dry_moves[i, state]
        both = np.concatenate([dry, all_moves[i, state] - dry]).cumsum()
        k = min(int(np.searchsorted(both, rng.random() * both[-1])), len(both) - 1)
        out[d], state = divmod(k, len(dry))
    return out
