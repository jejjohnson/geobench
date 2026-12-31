"""The quakes of Central Italy with their places, the rate of ETAS in space and time, its fit, and how to make its quakes.

Every quake has children: how many depends on its magnitude, when follows Omori and Utsu, and where is a cloud around it. Times are in days, places in km east and north of a centre, and magnitudes are counted from the smallest one, 3.
"""

from pathlib import Path
from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np
import pandas as pd
from quakes import CONFIG as RECORD, START, one_each, table_of_quakes
from scipy.optimize import minimize

from geobench.tutorials.globe import local_map
from geobench.tutorials.settings import read_settings


jax.config.update("jax_enable_x64", True)
HERE = Path(__file__).parent
CONFIG = read_settings(__file__)
WINDOW = np.array([CONFIG["window"]["x"], CONFIG["window"]["y"]])  # [axis, end]
AREA = float(np.prod(WINDOW[:, 1] - WINDOW[:, 0]))
SMALLEST = RECORD["magnitude"]
NAMES = tuple(CONFIG["priors"])
MIDDLE, WIDTH = np.array(list(CONFIG["priors"].values())).T
_turns = np.arange(CONFIG["directions"]) * 2 * np.pi / CONFIG["directions"]
ROUND = np.stack([np.sin(_turns), np.cos(_turns)], 1)  # [direction, axis]

# What each model knows. "omori" and "cloud" are the power laws in time and space, without them it's an exponential and a normal law
MODELS = {
    "library": (),
    "omori": ("omori",),
    "cloud": ("omori", "cloud"),
    "sizes": ("omori", "cloud", "sizes"),
    "etas": ("omori", "cloud", "sizes", "grow"),
    "stretched": ("omori", "cloud", "sizes", "grow", "stretch"),
    "normal": ("omori", "sizes", "grow"),
}
LABELS = {
    "library": [0, 1, 2, 5],
    "omori": [0, 1, 2, 3, 5],
    "cloud": [0, 1, 2, 3, 5, 6],
    "sizes": [0, 1, 2, 3, 4, 5, 6],
    "etas": [0, 1, 2, 3, 4, 5, 6, 7],
    "stretched": list(range(10)),
    "normal": [0, 1, 2, 3, 4, 5, 7],
}


class Quakes(NamedTuple):
    """`time` [n], `place` [n, 2], `size` [n] above the smallest magnitude."""

    time: np.ndarray
    place: np.ndarray
    size: np.ndarray

    def those(self, keep):
        return Quakes(*(v[keep] for v in self))


def to_km(north, east):
    """Km east and north of the centre. The window is so small that a flat map does."""
    return local_map(north, east, CONFIG["centre"], CONFIG["km_per_degree"])


def inside(place):
    return ((place >= WINDOW[:, 0]) & (place < WINDOW[:, 1])).all(-1)


def days_since(when):
    return (pd.Timestamp(when) - START) / pd.Timedelta("1D")


def all_quakes(other=True, everywhere=False):
    """The quakes in the window. Of a quake that was counted twice, the first time and place and the larger size. `other` gives Norcia the magnitude of other catalogues."""
    table = table_of_quakes()
    table = table[table.mw >= SMALLEST]
    days = table.day.to_numpy()
    time = one_each(days)
    which = np.searchsorted(time, days, side="right") - 1
    size = np.full(len(time), -np.inf)
    np.maximum.at(size, which, table.mw.to_numpy())
    first = table.iloc[np.searchsorted(days, time)]
    place = to_km(first.lat.to_numpy(), first.lon.to_numpy())
    if other:
        change = CONFIG["other_magnitude"]
        gap = np.abs(time - days_since(change["when"]))
        if gap.min() > change["within"] / 86400:
            raise ValueError("there's no quake at that time")
        size[gap.argmin()] = change["magnitude"]
    quakes = Quakes(time, place, size - SMALLEST)
    return quakes if everywhere else quakes.those(inside(place))


# ---- the rate


class Laws(NamedTuple):
    """The numbers of the model for each quake."""

    background: jax.Array  # quakes a day in the window
    children: jax.Array  # [n]
    c: jax.Array
    theta: jax.Array
    wide: jax.Array  # d², [n]
    rho: jax.Array
    stretch: jax.Array
    turn: jax.Array


def laws(model, q, size):
    """The laws from the numbers that are searched, in the order of the priors."""
    knows, zero = MODELS[model], 0.0 * size
    return Laws(
        jnp.exp(q[0]),
        jnp.exp(q[1] + (q[4] * size if "sizes" in knows else zero)),
        jnp.exp(q[2]),
        jnp.exp(q[3]),
        jnp.exp(2 * q[5] + (q[7] * size if "grow" in knows else zero)),
        jnp.exp(q[6]),
        jnp.exp(q[8]) if "stretch" in knows else jnp.ones(()),
        q[9],
    )


def fading(model, law, gap):
    """The density of the delay of a child [1/day]."""
    if "omori" in MODELS[model]:
        return law.theta / law.c * (1 + gap / law.c) ** (-1 - law.theta)
    return jnp.exp(-gap / law.c) / law.c


def come(model, law, gap, lib=jnp):
    """The share of the children that have come after `gap` days."""
    if "omori" in MODELS[model]:
        return -lib.expm1(-law.theta * lib.log1p(gap / law.c))
    return -lib.expm1(-gap / law.c)


def squared(law, move):
    """The squared distance, short along the long axis and long across it."""
    sine, cosine = jnp.sin(law.turn), jnp.cos(law.turn)
    along = move[..., 0] * sine + move[..., 1] * cosine
    across = move[..., 0] * cosine - move[..., 1] * sine
    return along**2 / law.stretch + across**2 * law.stretch


def cloud(model, law, far, wide):
    """The density of the place of a child [1/km²], from its squared distance."""
    if "cloud" in MODELS[model]:
        return law.rho / (jnp.pi * wide) * (1 + far / wide) ** (-1 - law.rho)
    return jnp.exp(-far / (2 * wide)) / (2 * jnp.pi * wide)


def nearer(model, law, far, wide):
    """The share of the children that are nearer than that."""
    if "cloud" in MODELS[model]:
        return -jnp.expm1(-law.rho * jnp.log1p(far / wide))
    return -jnp.expm1(-far / (2 * wide))


def to_edge(place):
    """The way from each place to the edge of the window, in every direction: [n, direction, axis]."""
    ray = np.where(np.abs(ROUND) < 1e-12, 1e-12, ROUND)
    low = (WINDOW[:, 0] - place[:, None]) / ray
    high = (WINDOW[:, 1] - place[:, None]) / ray
    return np.maximum(low, high).min(-1)[..., None] * ROUND


def share_inside(model, law, edge):
    """The part of each quake's cloud that lies in the window: its integral over the distance is known, and the one over the direction is a mean."""
    reach = nearer(model, law, squared(law, edge), law.wide[:, None])
    return (reach / squared(law, jnp.asarray(ROUND))).mean(1)


class Data(NamedTuple):
    """Quakes filled up to a round number, so that JAX compiles once for many records. `counts` says which ones are scored, `real` which ones are there."""

    time: jax.Array
    place: jax.Array
    size: jax.Array
    edge: jax.Array
    real: jax.Array
    counts: jax.Array
    start: float
    end: float


def filled(quakes, start, end, counts=None):
    """The quakes before `end`, ready for the likelihood of those from `start` on."""
    if counts is None:
        counts = np.ones(len(quakes.time), bool)
    counts = counts[quakes.time < end]
    quakes = quakes.those(quakes.time < end)
    many = len(quakes.time)
    rest = -(-max(many, 1) // CONFIG["places"]) * CONFIG["places"] - many
    place = np.pad(quakes.place, ((0, rest), (0, 0)))
    return Data(
        np.pad(quakes.time, (0, rest), constant_values=end),
        place,
        np.pad(quakes.size, (0, rest)),
        to_edge(place),
        np.arange(many + rest) < many,
        np.pad(counts & (quakes.time >= start), (0, rest)),
        float(start),
        float(end),
    )


def pairs(model, law, data):
    """What each quake (column) adds to the rate at each other one (row) [1/day/km²], and the same summed over the window [1/day]."""
    gap = data.time[:, None] - data.time[None]
    past = (gap > 0) & data.real
    when = fading(model, law, jnp.where(past, gap, 1.0))
    when = jnp.where(past, law.children * when, 0.0)
    far = squared(law, data.place[:, None] - data.place[None])
    share = share_inside(model, law, data.edge)
    return when * cloud(model, law, far, law.wide), when * share


def parts(model, q, data):
    """At each quake the logarithm of the rate at its place [1/day/km²] and of the one in the whole window [1/day], and the quakes that are expected from start to end."""
    law = laws(model, q, data.size)
    here, window = pairs(model, law, data)
    until = lambda day: come(model, law, jnp.maximum(day - data.time, 0.0))
    each = law.children * share_inside(model, law, data.edge) * data.real
    expected = law.background * (data.end - data.start)
    expected += (each * (until(data.end) - until(data.start))).sum()
    return (
        jnp.log(law.background / AREA + here.sum(1)),
        jnp.log(law.background + window.sum(1)),
        expected,
    )


def log_likelihood(model, q, data):
    """Σ log λ(t, x) − ∫∫ λ over the quakes that count."""
    logs, _, expected = parts(model, q, data)
    return jnp.where(data.counts, logs, 0.0).sum() - expected


def _loss(q, model, data):
    prior = 0.5 * (((q - MIDDLE) / WIDTH) ** 2).sum()
    return prior - log_likelihood(model, q, data)


loss = jax.jit(_loss, static_argnums=1)
slopes = jax.jit(jax.value_and_grad(_loss), static_argnums=1)
bends = jax.jit(jax.hessian(_loss), static_argnums=1)
parts_of = jax.jit(parts, static_argnums=0)


def fitted(model, data, start=MIDDLE):
    """The most likely numbers. The ones that a model has no use for stay at their prior."""
    found = minimize(
        lambda q: [np.asarray(v) for v in slopes(q, model, data)], start, jac=True
    )
    return found.x


def described(model, q):
    """The numbers in their own units, by name."""
    out = dict(zip(NAMES, np.asarray(q).tolist(), strict=True))
    for name in ("background", "children", "soon", "fade", "near", "far", "stretch"):
        out[name] = float(np.exp(out[name]))
    return {NAMES[i]: out[NAMES[i]] for i in LABELS[model]}


# ---- the sizes, and made quakes


def slope_of_sizes(size):
    """β of Gutenberg and Richter: the sizes above the smallest one follow an exponential law with mean 1/β. b is β / ln 10."""
    return 1 / np.mean(size)


def made_sizes(beta, many, rng, largest=None):
    top = (CONFIG["largest"] if largest is None else largest) - SMALLEST
    return -np.log1p(rng.random(many) * np.expm1(-beta * top)) / beta


def make(model, q, beta, past, start, end, rng, largest=None):
    """Made quakes in the window from `start` to `end`, given the ones of the past, family by family. A child outside the window is lost, with its children: the rate doesn't know of it either."""
    numbers = laws(model, jnp.asarray(q), jnp.zeros(1))
    background, k, c, theta, wide, rho, stretch, turn = (
        float(np.ravel(v)[0]) for v in numbers
    )
    alpha = q[4] if "sizes" in MODELS[model] else 0.0
    grow = q[7] if "grow" in MODELS[model] else 0.0
    sine, cosine = np.sin(turn), np.cos(turn)
    omori, power = "omori" in MODELS[model], "cloud" in MODELS[model]

    def until(gap):
        gap = np.maximum(gap, 0.0) / c
        return -np.expm1(-theta * np.log1p(gap)) if omori else -np.expm1(-gap)

    def children(of):
        done, all_of = until(start - of.time), until(end - of.time)
        # numpy draws no larger mean; such a record runs away below
        mean = k * np.exp(alpha * of.size) * (all_of - done)
        many = rng.poisson(np.minimum(mean, CONFIG["largest_mean"]))
        # a part at a time, since only the children inside the window count towards the limit
        last, most, found, kept = np.cumsum(many), CONFIG["most"], [], 0
        for begin in range(0, max(int(many.sum()), 1), most):
            of_whom = np.searchsorted(
                last, np.arange(begin, min(begin + most, many.sum())), side="right"
            )
            total, size = len(of_whom), of.size[of_whom]
            late = np.log1p(
                -done[of_whom] - (all_of - done)[of_whom] * rng.random(total)
            )
            delay = c * (np.expm1(-late / theta) if omori else -late)
            u, turned = np.log1p(-rng.random(total)), rng.uniform(0, 2 * np.pi, total)
            far = np.expm1(-u / rho) if power else -2 * u
            far = np.sqrt(far * (wide * np.exp(grow * size)))
            along = far * np.cos(turned) * np.sqrt(stretch)
            across = far * np.sin(turned) / np.sqrt(stretch)
            move = np.stack(
                [along * sine + across * cosine, along * cosine - across * sine], -1
            )
            place = of.place[of_whom] + move
            keep = inside(place)
            kept += keep.sum()
            if kept > most:
                raise OverflowError("the record has run away")
            found.append(
                Quakes(
                    (of.time[of_whom] + delay)[keep],
                    place[keep],
                    made_sizes(beta, keep.sum(), rng, largest),
                )
            )
        return Quakes(*(np.concatenate(v) for v in zip(*found, strict=True)))

    many = rng.poisson(background * (end - start))
    now = Quakes(
        rng.uniform(start, end, many),
        rng.uniform(*WINDOW.T, (many, 2)),
        made_sizes(beta, many, rng, largest),
    )
    first = children(past) if len(past.time) else now.those(slice(0))
    now = Quakes(*(np.concatenate(v) for v in zip(now, first, strict=True)))
    families, total = [now], len(now.time)
    while len(now.time):
        now = children(now)
        families.append(now)
        total += len(now.time)
        if total > CONFIG["most"]:
            raise OverflowError("the record has run away")
    made = Quakes(*(np.concatenate(v) for v in zip(*families, strict=True)))
    return made.those(np.argsort(made.time))
