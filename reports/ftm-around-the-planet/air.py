"""A gas carried around the globe by the winds of 2019, on boxes of 4 by 5 degrees and
29 layers. Every page of the chapter uses it.

The air comes first: what blows through the walls is mended until it adds up with the
weight of the air (`mend`). Then every gas rides on the same flows (`carry`), so that an
evenly mixed gas stays evenly mixed.
"""

from functools import partial
from pathlib import Path
from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np
import scipy.sparse as sp
from scipy.sparse.linalg import splu

from geobench.tutorials.settings import read_settings


jax.config.update("jax_enable_x64", True)
CONFIG = read_settings(__file__)
HERE = Path(__file__).resolve().parent
RADIUS, G, DAY = CONFIG["radius"], CONFIG["gravity"], 86400.0
LAT = np.array([-90, *np.arange(-88, 90, 4), 90.0])  # the walls between rows
ROWS = (LAT[1:] + LAT[:-1]) / 2
COLUMNS = np.arange(-180, 180, 5.0)
AREA = (
    RADIUS**2 * np.deg2rad(5) * np.diff(np.sin(np.deg2rad(LAT)))[:, None] * np.ones(72)
)  # m2
TALL = RADIUS * np.deg2rad(np.diff(LAT))  # m, a box from south to north
WIDE = RADIUS * np.cos(np.deg2rad(ROWS)) * np.deg2rad(5)  # m, from west to east
DT = DAY / CONFIG["steps"]  # s
BELTS = CONFIG["belts"]  # (rows next to each pole, short steps in each step)


class Air(NamedTuple):
    """What moves in each day. Flows are in kg/s, positive to the east, north and up."""

    east: jax.Array  # (day, layer, row, column), through the east wall
    north: jax.Array  # (day, layer, row - 1, column), through the north wall
    mass: jax.Array  # (day + 1, layer, row, column), kg of dry air at 00 UTC
    lifted: jax.Array  # (day, layer - 1, row, column), in storms, through the ceiling
    stirred: jax.Array  # (day, layer - 1, row, column), to and fro through the ceiling


def gathers(east, north):
    """What flows out of each box less what flows in   [kg/s]. A pole is one box."""
    out = east - np.roll(east, 1, -1)
    out[..., 1:, :] -= north
    out[..., :-1, :] += north
    out[..., 0, :] = out[..., 0, :].mean(-1, keepdims=True)
    out[..., -1, :] = out[..., -1, :].mean(-1, keepdims=True)
    return out


def network():
    """The boxes of a column of air and the walls between them, as a sparse problem."""
    box = np.arange(46 * 72).reshape(46, 72)
    box[0], box[-1] = 0, 45 * 72
    east = (TALL / WIDE)[:, None] * np.ones(72)
    east[[0, -1]] = 0
    north = np.cos(np.deg2rad(LAT[1:-1]))[:, None] * RADIUS * np.deg2rad(5)
    north = north / (RADIUS * np.deg2rad(np.diff(ROWS)))[:, None] * np.ones(72)
    a = np.concatenate([box.ravel(), box[:-1].ravel()])
    b = np.concatenate([np.roll(box, -1, 1).ravel(), box[1:].ravel()])
    w = np.concatenate([east.ravel(), north.ravel()])
    size = 46 * 72
    table = sp.coo_matrix(
        (np.concatenate([w, w, -w, -w]), (np.r_[a, b, a, b], np.r_[a, b, b, a])),
        shape=(size, size),
    ).tocsc()
    used = np.unique(box)[1:]  # the south pole is the reference
    return box, east, north, used, splu(table[used][:, used].tocsc())


def mend(east, north, mass, seconds=DAY):
    """Flows that add up with the weight of the air: the smallest push, the same at all
    heights, that closes each column. `seconds` lie between two weights. Gives the flows
    and the push   [kg/s]."""
    box, we, wn, used, solve = network()
    days = len(east)
    east, north = east.copy(), north.copy()
    push = np.zeros(days)
    for d in range(days):
        east[d][:, [0, -1]] = 0
        change = (mass[d + 1] - mass[d]).sum(0) / seconds
        over = gathers(east[d], north[d]).sum(0) + change
        right = np.bincount(box.ravel(), over.ravel(), 46 * 72)
        level = np.zeros(46 * 72)
        level[used] = solve.solve(-right[used])
        level = level[box]
        fe = we * (level - np.roll(level, -1, 1))
        fn = wn * (level[:-1] - level[1:])
        share = mass[d] / mass[d].sum(0)
        east[d] += fe * (share + np.roll(share, -1, -1)) / 2
        north[d] += fn * (share[:, 1:] + share[:, :-1]) / 2
        push[d] = np.sqrt((fn**2).mean())
    return east, north, push


def load(mended=True, parts=False):
    """The winds of the year, ready to use."""
    file = np.load(HERE / ("data/winds_by_parts.npz" if parts else "data/winds.npz"))
    mass = file["mass"].astype(float) * AREA
    mass[:, :, [0, -1]] = mass[:, :, [0, -1]].mean(-1, keepdims=True)
    mass *= mass[0].sum() / mass.sum((1, 2, 3), keepdims=True)  # dry air is never lost
    east, north = file["east"].astype(float), file["north"].astype(float)
    east, north = (f[: len(mass) - 1] for f in (east, north))
    if mended:
        east, north, _ = mend(east, north, mass, DAY / 8 if parts else DAY)
    if parts:
        return east, north, mass
    lifted = file["lifted"][:, 1:-1].astype(float) * AREA
    high = file["high"].astype(float)
    middle = (high[:, 1:] + high[:, :-1]) / 2
    dense = mass[:-1] / AREA / np.diff(high, axis=1)  # kg/m3
    dense = (dense[:, 1:] + dense[:, :-1]) / 2
    blend = CONFIG["stir"] * file["stirred"][:, 1:-1]  # m2/s
    stirred = dense * blend / np.diff(middle, axis=1) * AREA
    return Air(
        *(x.astype(np.float32) for x in (east, north)),
        mass,
        *(x.astype(np.float32) for x in (lifted, stirred)),
    )


def rise(east, north, before, after):
    """What goes up through the ceiling of each layer but the last, so that the weight
    of every box ends up right   [kg/s]."""
    out = east - jnp.roll(east, 1, -1)
    out = out.at[..., 1:, :].add(-north).at[..., :-1, :].add(north)
    poles = jnp.array([0, -1])
    out = out.at[..., poles, :].set(out[..., poles, :].mean(-1, keepdims=True))
    need = (after - before) / DAY + out
    return jnp.cumsum(need[::-1], 0)[::-1][1:]


def slope(x, axis):
    """The limited slope in each box: no new highs, no new lows (van Leer)."""
    right = jnp.roll(x, -1, axis) - x
    left = jnp.roll(right, 1, axis)
    both = right * left
    safe = jnp.where(both > 0, right + left, 1.0)
    return jnp.where(both > 0, 2 * both / safe, 0.0)


def sweep(x, mass, flow, axis, steep):
    """Move a gas along one axis. `flow` is the air that leaves through the far wall of
    each box in this step [kg]; x is the gas's mixing ratio."""
    far = lambda v: jnp.roll(v, -1, axis)
    part = jnp.where(flow > 0, flow / mass, -flow / far(mass))
    here, there = x + (1 - part) * steep / 2, far(x) - (1 - part) * far(steep) / 2
    gas = flow * jnp.where(flow > 0, here, there)
    new = mass - flow + jnp.roll(flow, 1, axis)
    return (x * mass - gas + jnp.roll(gas, 1, axis)) / new, new


def around(x, mass, flow):
    """West to east, where the boxes near the poles take short steps."""
    new, left = sweep(x, mass, flow, -1, slope(x, -1))
    first = 1  # the poles themselves are one box each
    for rows, turns in BELTS:
        last = first + rows
        belt = jnp.r_[jnp.arange(first, last), jnp.arange(46 - last, 46 - first)]
        thin = flow[..., belt, :] / turns

        def one(state, _, thin=thin):
            x, m = state
            return sweep(x, m, thin, -1, slope(x, -1)), None

        start = (x[..., belt, :], mass[..., belt, :])
        (xb, mb), _ = jax.lax.scan(one, start, None, turns)
        new, left = new.at[..., belt, :].set(xb), left.at[..., belt, :].set(mb)
        first = last
    return new, left


def cap(x, mass):
    """The boxes that meet at a pole are one box."""
    poles = jnp.array([0, -1])
    gas = (x * mass)[..., poles, :].mean(-1, keepdims=True)
    air = mass[..., poles, :].mean(-1, keepdims=True)
    return x.at[..., poles, :].set(gas / air), mass.at[..., poles, :].set(air)


def storms(x, mass, lifted):
    """Air from below goes up in towers and comes out where they end, and the air
    around them sinks   [x]."""
    flux = jnp.concatenate(
        [jnp.zeros_like(lifted[:1]), lifted, jnp.zeros_like(lifted[:1])]
    )

    def level(tower, at):
        below, above, here = at
        joins = jnp.maximum(above - below, 0)  # what the tower takes in at this height
        mixed = (below * tower + joins * here) / jnp.maximum(below + joins, 1e-30)
        return mixed, mixed

    _, tower = jax.lax.scan(level, jnp.zeros_like(x[0]), (flux[:-1], flux[1:], x))
    up = lifted * (tower[:-1] - x[1:])  # net of the air that sinks
    up = jnp.concatenate([jnp.zeros_like(up[:1]), up, jnp.zeros_like(up[:1])])
    return x + (up[:-1] - up[1:]) / mass


def stir(x, mass, blend):
    """To and fro between neighbours, solved at the end of the step so that it can be
    fast: (m + dt L) x' = m x."""
    edge = jnp.zeros_like(blend[:1])
    below, above = jnp.concatenate([edge, blend]), jnp.concatenate([blend, edge])

    def down(carry, at):
        c, d = carry
        m, b, a, y = at
        rest = m + b + a - b * c
        new = (a / rest, (m * y + b * d) / rest)
        return new, new

    _, (c, d) = jax.lax.scan(
        down, (jnp.zeros_like(x[0]), jnp.zeros_like(x[0])), (mass, below, above, x)
    )

    def back(y, at):
        y = at[1] + at[0] * y
        return y, y

    return jax.lax.scan(back, jnp.zeros_like(x[0]), (c, d), reverse=True)[1]


def step(x, mass, flows, more, decay, with_storms=True, with_stirring=True):
    """One step of `DT` for one gas: around, north and south, up and down, storms,
    mixing near the ground, sources and losses. Gives the gas and the air."""
    east, north, up, lifted, blend = flows
    x, mass = around(x, mass, east)
    north = jnp.concatenate([north, jnp.zeros_like(north[..., :1, :])], -2)
    x, mass = sweep(x, mass, north, -2, ends(slope(x, -2), -2))
    x, mass = cap(x, mass)
    up = jnp.concatenate([up, jnp.zeros_like(up[:1])])
    x, mass = sweep(x, mass, up, 0, ends(slope(x, 0), 0))
    if with_storms:
        x = storms(x, mass, lifted)
    if with_stirring:
        x = stir(x, mass, blend)
    return (x + more / mass) * decay, mass


def ends(steep, axis):
    """No slope in the first and the last box."""
    steep = jnp.moveaxis(steep, axis, 0)
    return jnp.moveaxis(steep.at[jnp.array([0, -1])].set(0), 0, axis)


@partial(jax.jit, static_argnames=("with_storms", "with_stirring"))
def carry(x, today, more, loss, with_storms=True, with_stirring=True):
    """A day of many gases at once, `x` (gas, layer, row, column).

    `more` is what comes in, [x kg/s], and `loss` what goes, [1/s], in the same shape.
    Gives the gases at the end and their means over the day."""
    east, north, before, after, lifted, blend = today
    up = rise(east, north, before, after)
    flows = tuple(f * DT for f in (east, north, up, lifted, blend))
    move = partial(step, with_storms=with_storms, with_stirring=with_stirring)
    decay = jnp.exp(-loss * DT)

    def one(state, _):
        x, mass, total = state
        x, new = jax.vmap(move, (0, None, None, 0, 0), (0, None))(
            x, mass, flows, more * DT, decay
        )
        return (x, new, total + x), None

    (x, _, total), _ = jax.lax.scan(
        one, (x, before, jnp.zeros_like(x)), None, CONFIG["steps"]
    )
    return x, total / CONFIG["steps"]


def day_of(air, d, kind=float):
    """The flows of day `d`, for `carry`."""
    return tuple(
        jnp.asarray(v, kind)
        for v in (
            air.east[d],
            air.north[d],
            air.mass[d],
            air.mass[d + 1],
            air.lifted[d],
            air.stirred[d],
        )
    )
