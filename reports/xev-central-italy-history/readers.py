"""Rates that are read from the quakes so far: a recurrent network, the power law of tutorial 16.2 with the magnitudes of the quakes, and the power law times a network.

Each one has a state that is updated at a quake and a rate that follows from the state and the time since then, so pyrox-xtreme's `history_intensity_log_prob` gives the likelihood of all of them. Times are in days.
"""

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import optax
from jax.scipy.special import gammaln
from posterior import CONFIG as SUMS, RATES
from pyrox_xtreme.point_processes.primitives import (
    history_intensity,
    history_intensity_log_prob,
)
from quakes import KERNELS

from geobench.tutorials.settings import read_settings


CONFIG = read_settings(__file__)
SHORT = CONFIG["short"]


def on_a_log_axis(gap):
    """A time since the last quake as a number of order one: each step is a factor of e to the `scale`."""
    return jnp.log(gap / SHORT + 1) / CONFIG["scale"] - 1


class Power(eqx.Module):
    """The power law: a background, and children whose number grows with the magnitude."""

    q: jax.Array  # logarithms of the background, the children, c and θ, and the slope of the magnitude
    marked: bool = eqx.field(static=True)

    def __init__(self, key, marked):
        self.q = jnp.array(CONFIG["power"]["middle"], float)
        self.marked = marked

    def start(self):
        return jnp.zeros(len(RATES))

    def update(self, left, gap, size):
        born = jnp.exp(self.q[4] * size) if self.marked else 1.0
        return jnp.exp(-RATES * gap) * left + born

    def rate(self, left, since):
        # the power law as a sum of exponentials, as in tutorial 16.3
        base, n, c, theta = jnp.exp(self.q[:4])
        share = (1 + theta) * jnp.log(RATES) - c * RATES - gammaln(1 + theta)
        share = jnp.exp(share + theta * jnp.log(c)) * theta * SUMS["rates"]["step"]
        return base + n * jnp.exp(-since[:, None] * RATES) @ (share * left)

    def log_prior(self):
        middle, width = (jnp.array(CONFIG["power"][k]) for k in ("middle", "width"))
        return -0.5 * (((self.q - middle) / width) ** 2).sum()


class Net(eqx.Module):
    """A recurrent network reads the gaps and the magnitudes, and a second one turns its state and the time since the last quake into a number."""

    cell: eqx.nn.GRUCell
    out: eqx.nn.MLP
    marked: bool = eqx.field(static=True)

    def __init__(self, key, marked):
        a, b = jax.random.split(key)
        size = CONFIG["net"]["state"]
        self.cell = eqx.nn.GRUCell(2, size, key=a)
        self.out = eqx.nn.MLP(size + 1, 1, CONFIG["net"]["width"], 1, jnp.tanh, key=b)
        self.marked = marked

    def start(self):
        return jnp.zeros(CONFIG["net"]["state"])

    def update(self, h, gap, size):
        size = size if self.marked else jnp.zeros(())
        return self.cell(jnp.array([on_a_log_axis(gap), size]), h)

    def read(self, h, since):
        at = on_a_log_axis(since)
        return jax.vmap(lambda u: self.out(jnp.append(h, u))[0])(at)

    def rate(self, h, since):
        # the network only has to say how far the rate is from this decay
        return jnp.exp(self.read(h, since)) / (since + CONFIG["decay"])

    def log_prior(self):
        weights = jax.tree.leaves(eqx.filter(self, eqx.is_inexact_array))
        return -0.5 * sum((w**2).sum() for w in weights) / CONFIG["net"]["spread"] ** 2


class Both(eqx.Module):
    """The power law times the exponential of a network, which starts at zero."""

    power: Power
    net: Net

    def __init__(self, key, marked):
        net = Net(key, marked)
        last = lambda n: (n.out.layers[-1].weight, n.out.layers[-1].bias)
        self.net = eqx.tree_at(last, net, tuple(0 * v for v in last(net)))
        self.power = Power(key, marked)

    def start(self):
        return self.power.start(), self.net.start()

    def update(self, state, gap, size):
        return self.power.update(state[0], gap, size), self.net.update(
            state[1], gap, size
        )

    def rate(self, state, since):
        return self.power.rate(state[0], since) * jnp.exp(
            self.net.read(state[1], since)
        )

    def log_prior(self):
        return self.power.log_prior() + self.net.log_prior()


KINDS = {"power": Power, "net": Net, "both": Both}


def integral(reader, nodes):
    """∫₀ λ(state, τ) dτ on Gauss–Legendre nodes that are even in the logarithm of the time, since the rate falls within minutes and gaps last days."""
    x, w = np.polynomial.legendre.leggauss(nodes)

    def of(state, since):
        end = jnp.log1p(since / SHORT)[:, None]
        u = 0.5 * end * (x + 1)
        rate = reader.rate(state, (SHORT * jnp.expm1(u)).ravel()).reshape(u.shape)
        return (0.5 * end * w * rate * SHORT * jnp.exp(u)).sum(1)

    return of


def log_prob(reader, times, sizes, end, nodes=CONFIG["nodes"]):
    """The log-likelihood of the quakes before `end`, in days. The later ones are masked."""
    mask = times < end
    return history_intensity_log_prob(
        jnp.where(mask, times, end),
        mask,
        end,
        reader.start(),
        reader.update,
        reader.rate,
        marks=sizes,
        integral=integral(reader, nodes),
    )


def rate_at(reader, when, times, sizes):
    """The rate at some times, given the quakes before each."""
    mask = jnp.ones(len(times), bool)
    return history_intensity(
        when,
        times,
        mask,
        reader.start(),
        reader.update,
        reader.rate,
        marks=sizes,
    )


@eqx.filter_jit
def trained(reader, times, sizes, end, updates, stop=None, rate=CONFIG["adam"]["rate"]):
    """The most likely weights and numbers given the quakes before `end`, by Adam from where the reader is. With `stop`, the quakes from there to `end` aren't fitted: the update that says most about them is kept, which is early stopping."""
    params, still = eqx.partition(reader, eqx.is_inexact_array)
    pace = optax.cosine_decay_schedule(rate, updates)
    clip = optax.clip_by_global_norm(CONFIG["adam"]["clip"])
    adam = optax.chain(clip, optax.adam(pace))

    def loss(params):
        reader = eqx.combine(params, still)
        whole = log_prob(reader, times, sizes, end)
        if stop is None:
            return -whole - reader.log_prior(), -jnp.inf
        fitted = log_prob(reader, times, sizes, stop)
        return -fitted - reader.log_prior(), whole - fitted

    def update(state, _):
        params, memory, best, kept = state
        (value, told), slope = jax.value_and_grad(loss, has_aux=True)(params)
        kept = jax.tree.map(lambda a, b: jnp.where(told > best, a, b), params, kept)
        change, memory = adam.update(slope, memory)
        new = optax.apply_updates(params, change)
        return (new, memory, jnp.maximum(told, best), kept), value

    first = params, adam.init(params), -jnp.inf, params
    state, _ = jax.lax.scan(update, first, None, updates)
    return eqx.combine(state[0 if stop is None else 3], still)


def made(rng, numbers, end):
    """A made catalogue of the power law with magnitudes: the times and the magnitudes above the smallest one, family by family."""
    base, n, c, theta, slope = (
        numbers[k] for k in ("base", "n", "c", "theta", "slope")
    )
    size = lambda many: rng.exponential(numbers["size"], many)
    born = rng.uniform(0, end, rng.poisson(base * end))
    now = born, size(len(born))
    all_of = [now]
    while len(now[0]):
        many = rng.poisson(n * np.exp(slope * now[1]))
        delay = KERNELS["power"].delay(rng.random(many.sum()), (c, theta))
        born = np.repeat(now[0], many) + delay
        born = born[born < end]
        now = born, size(len(born))
        all_of.append(now)
    times, sizes = (np.concatenate(v) for v in zip(*all_of, strict=True))
    order = np.argsort(times)
    return times[order], sizes[order]
