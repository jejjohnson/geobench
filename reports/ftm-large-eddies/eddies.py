"""A small large-eddy model of the lower air, and gas in it.

The air is a box of cubes of side Δ, periodic to the sides, with a floor and a lid. On
the faces of the cubes sit the winds u, v and w, in their middles the temperature θ, the
pressure and the gas:

    ∂u/∂t = −∇·(u u) − ∇p + g (θ − ⟨θ⟩)/θ₀ ẑ + ∇·(2 K S),   ∇·u = 0
    ∂θ/∂t = −∇·(u θ) + ∇·(K/Pr ∇θ),   ∂C/∂t = −∇·(u C) + ∇·(K/Pr ∇C) + source

What is smaller than a cube is Smagorinsky's, K = (c_s Δ)² |S| √(1 − Ri/Pr). The floor
slows the wind by the law of the wall, and gives off heat.
"""

from functools import partial

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
from spectraldiffx import MixedBCHelmholtzSolver3D


GRAVITY, KARMAN = 9.81, 0.4
up = lambda f, axis: jnp.roll(f, -1, axis)  # the neighbour ahead, periodic
down = lambda f, axis: jnp.roll(f, 1, axis)
Z, Y, X = -3, -2, -1


def above(f):
    """The cell above; the top one has itself."""
    return jnp.concatenate([f[1:], f[-1:]], 0)


def below(f):
    """The cell below; the lowest one has itself."""
    return jnp.concatenate([f[:1], f[:-1]], 0)


class Air(eqx.Module):
    """The settings of a run: the cubes, the push, the floor."""

    size: float = eqx.field(static=True)  # Δ [m]
    heat: float  # w'θ' at the floor [K m/s]
    roughness: float  # z₀ [m]
    wind: float  # the mean wind that is held [m/s]
    constant: float = 0.18  # c_s
    prandtl: float = 1 / 3
    warm: float = 300.0  # θ₀ [K]
    calm: float = eqx.field(static=True, default=0.2)  # share of the box at the top where waves are damped
    damped: float = eqx.field(static=True, default=60.0)  # s: how fast, at the very top
    lull: float = eqx.field(static=True, default=0.1)  # m/s: the gust that is there even in still air
    least: float = eqx.field(static=True, default=0.03)  # m/s: the smallest u* that the law of the wall is asked for
    guess: float = eqx.field(static=True, default=0.1)  # the first u*, as a share of the wind
    rounds: int = eqx.field(static=True, default=6)  # how often u* is corrected


def strain(u, v, w, d):
    """|S|² = 2 S_ij S_ij in the middle of each cell; the shear parts are means over the
    four edges around it."""
    ux, vy = (u - down(u, X)) / d, (v - down(v, Y)) / d
    wz = (w - jnp.concatenate([jnp.zeros_like(w[:1]), w[:-1]], 0)) / d
    edge = lambda f, a, b: (f + down(f, a) + down(f, b) + down(down(f, a), b)) / 4
    xy = edge(((up(u, Y) - u) / d + (up(v, X) - v) / d) ** 2, X, Y)

    def vertical(h, a):  # at the edge on top of each cell; the floor has none
        q = ((above(h) - h) / d + (up(w, a) - w) / d) ** 2
        q = q.at[-1].set(0.0)
        q = (q + down(q, a)) / 2
        low = jnp.concatenate([q[:1], q[:-1]], 0)  # the lowest cell takes its upper edge
        return (q + low) / 2

    return 2 * (ux**2 + vy**2 + wz**2) + xy + vertical(u, X) + vertical(v, Y)


def mixing(air, u, v, w, t, z):
    """K of what is smaller than a cell   [m²/s]."""
    d = air.size
    slope = GRAVITY / air.warm * (above(t) - below(t)) / (2 * d)
    square = strain(u, v, w, d)
    # a cell near the floor holds smaller eddies: Mason and Thomson's length
    length = 1 / jnp.sqrt(1 / (air.constant * d) ** 2 + 1 / (KARMAN * (z + air.roughness)) ** 2)
    return length**2 * jnp.sqrt(jnp.maximum(square - slope / air.prandtl, 0.0))


def limited(f, flow, axis, d):
    """∂(u f)/∂x with van Leer's limiter: no new highs or lows. `flow` is at the face
    ahead of each cell."""
    if axis == Z:
        n, a = above(f), below(f)
        nn = above(n)
    else:
        n, a = up(f, axis), down(f, axis)
        nn = up(n, axis)
    step = n - f

    def face(near, back):
        r = back * step
        return near + jnp.where(r > 0, r / jnp.where(r > 0, back + step, 1.0), 0.0)

    ahead = jnp.where(flow > 0, face(f, f - a), n - jnp.where((nn - n) * step > 0, (nn - n) * step / jnp.where((nn - n) * step > 0, nn - n + step, 1.0), 0.0))
    flux = flow * ahead
    if axis == Z:
        return (flux - jnp.concatenate([jnp.zeros_like(flux[:1]), flux[:-1]], 0)) / d
    return (flux - down(flux, axis)) / d


def scalar(f, u, v, w, k, d, floor=0.0):
    """−∇·(u f) + ∇·(k ∇f), with a flux through the floor."""
    out = -limited(f, u, X, d) - limited(f, v, Y, d) - limited(f, w, Z, d)
    for axis in (X, Y):
        flux = (k + up(k, axis)) / 2 * (up(f, axis) - f) / d
        out += (flux - down(flux, axis)) / d
    flux = (k + above(k)) / 2 * (above(f) - f) / d
    low = jnp.concatenate([jnp.full_like(flux[:1], -floor), flux[:-1]], 0)
    return out + (flux - low) / d


def carry(c, u, v, w, k, d, dt):
    """One step of a gas that the air carries: x, then y, then z, each with van Leer's
    limiter and the part of a face that the wind has swept (Lax and Wendroff). Nothing is
    made or lost, and there are no new highs or lows while no wind crosses a cell in a
    step.

    `air` is how full of air a cell is between the three: the winds that go in and out
    of it cancel only together.
    """
    full, out = jnp.ones_like(c), c
    for axis, flow in ((X, u), (Y, v), (Z, w)):
        ahead = above if axis == Z else partial(up, axis=axis)
        behind = below if axis == Z else partial(down, axis=axis)
        n = ahead(out)
        step, swept = n - out, jnp.abs(flow) * dt / d

        def bend(other, step=step):
            same = other * step > 0
            return jnp.where(same, other * step / jnp.where(same, other + step, 1.0), 0.0)

        face = jnp.where(
            flow > 0,
            out + (1 - swept) * bend(out - behind(out)),
            n - (1 - swept) * bend(ahead(n) - n),
        )
        gone = dt / d * (flow * face - (k + ahead(k)) / 2 * step / d)
        wind = dt / d * flow
        if axis == Z:
            back = lambda f: jnp.concatenate([jnp.zeros_like(f[:1]), f[:-1]], 0)
        else:
            back = partial(down, axis=axis)
        mass = full * out - (gone - back(gone))
        full = full - (wind - back(wind))
        out = mass / full
    return out


def wall(air, u, v):
    """The drag of the floor on the lowest winds, −u*² u/|u|, with u* from the law of the
    wall in warm air, from the mean wind of the layer."""
    d = air.size
    uc, vc = (u[0] + down(u[0], X)) / 2, (v[0] + down(v[0], Y)) / 2
    speed = jnp.sqrt(uc**2 + vc**2 + air.lull**2)
    mean, z = speed.mean(), d / 2

    def better(star, _):
        ol = -KARMAN * GRAVITY * air.heat / air.warm / jnp.maximum(star, air.least) ** 3
        q = (1 - 16 * jnp.minimum(z * ol, 0.0)) ** 0.25
        psi = 2 * jnp.log((1 + q) / 2) + jnp.log((1 + q**2) / 2) - 2 * jnp.arctan(q) + jnp.pi / 2
        return KARMAN * mean / jnp.maximum(jnp.log(z / air.roughness) - psi, 1.0), None

    star, _ = jax.lax.scan(better, air.guess * mean, None, length=air.rounds)
    drag = star**2 / mean**2 * speed
    return -(drag + up(drag, X)) / 2 * u[0], -(drag + up(drag, Y)) / 2 * v[0], star


def winds(air, u, v, w, t, k):
    """What changes the winds, but for the pressure: advection that keeps the energy, the
    small eddies, warmth and the floor."""
    d = air.size
    mid = lambda f, a: (f + up(f, a)) / 2
    back = lambda f, a: (f - down(f, a)) / d
    pad = lambda f: jnp.concatenate([jnp.zeros_like(f[:1]), f], 0)  # a flux at floor .. lid

    ux, vx, wx = mid(u, X), mid(v, X), mid(w, X)  # ux in the cell ahead; vx, wx on edges
    uy, wy = mid(u, Y), mid(w, Y)
    vy = mid(v, Y)
    uz, vz = (u + above(u)) / 2, (v + above(v)) / 2  # the top is the lid: w = 0 there
    kxy = mid(mid(k, X), Y)
    kz = (k + above(k)) / 2
    kxz, kyz = mid(kz, X), mid(kz, Y)
    # stresses: in the cells
    k1x, k1y = up(k, X), up(k, Y)
    xx = -ux * ux + 2 * k1x * (up(u, X) - u) / d
    yy = -vy * vy + 2 * k1y * (up(v, Y) - v) / d
    # and on the edges
    xy = -uy * vx + kxy * ((up(u, Y) - u) + (up(v, X) - v)) / d
    xz = -uz * wx + kxz * ((above(u) - u) + (up(w, X) - w)) / d
    yz = -vz * wy + kyz * ((above(v) - v) + (up(w, Y) - w)) / d
    xz, yz = xz.at[-1].set(0.0), yz.at[-1].set(0.0)
    fx, fy, star = wall(air, u, v)
    low = lambda s, f: jnp.concatenate([-f[None], s[:-1]], 0)
    du = back(xx, X) + back(xy, Y) + (xz - low(xz, fx)) / d
    dv = back(xy, X) + back(yy, Y) + (yz - low(yz, fy)) / d
    wc = (w + pad(w)[:-1]) / 2  # in the cells
    zz = -wc * wc + 2 * k * (w - pad(w)[:-1]) / d
    push = GRAVITY / air.warm * (t - t.mean((Y, X), keepdims=True))
    dw = back(xz, X) + back(yz, Y) + (above(zz) - zz) / d + (push + above(push)) / 2
    return du, dv, dw.at[-1].set(0.0), star


def without_divergence(air, u, v, w):
    """The winds after the pressure has done its work."""
    d = air.size
    pad = jnp.concatenate([jnp.zeros_like(w[:1]), w[:-1]], 0)
    gap = (u - down(u, X)) / d + (v - down(v, Y)) / d + (w - pad) / d
    p = MixedBCHelmholtzSolver3D(d, d, d, bc_z="neumann_stag")(gap)
    return u - (up(p, X) - p) / d, v - (up(p, Y) - p) / d, (w - (above(p) - p) / d).at[-1].set(0.0)


def change(air, state, sponge):
    u, v, w, t = state
    z = (jnp.arange(u.shape[0]) + 0.5)[:, None, None] * air.size
    k = mixing(air, u, v, w, t, z)
    du, dv, dw, star = winds(air, u, v, w, t, k)
    kh = k / air.prandtl
    dt = scalar(t, u, v, w, kh, air.size, air.heat)
    rows = lambda f: f - f.mean((Y, X), keepdims=True)
    du, dv, dw = du - sponge * rows(u), dv - sponge * rows(v), dw - sponge * w
    return (du, dv, dw, dt - sponge * rows(t)), star, k


@partial(jax.jit, static_argnames="steps")
def march(air, state, dt, steps, sources, keep):
    """`steps` steps of Shu and Osher's third-order scheme. `keep` is 0 where gas is taken
    out, upwind of the source, and 1 elsewhere."""
    n = state[0].shape[0]
    z = (jnp.arange(n) + 0.5) / n
    sponge = (jnp.clip((z - 1 + air.calm) / air.calm, 0, 1) ** 2 / air.damped)[:, None, None]
    add = lambda a, s, b, r, c: jax.tree.map(lambda p, q, r_: a * p + b * (q + c * r_), s, r[0], r[1])

    def fix(s):
        u, v, w, t = s
        # the mean wind is held by a push that is the same everywhere
        m = (z < 1 - air.calm)[:, None, None]
        share = m.sum() * u.shape[1] * u.shape[2]
        u = u + air.wind - (u * m).sum() / share
        v = v - (v * m).sum() / share
        return *without_divergence(air, u, v, w), t

    def one(held, _):
        s, gas = held[:4], held[4]
        rate, star, _ = change(air, s, sponge)
        a = fix(add(0.0, s, 1.0, (s, rate), dt))
        rate, *_ = change(air, a, sponge)
        b = fix(add(0.75, s, 0.25, (a, rate), dt))
        rate, _, k = change(air, b, sponge)
        c = fix(add(1 / 3, s, 2 / 3, (b, rate), dt))
        # the gas goes with the winds in the middle of the step
        mean = [(p + q) / 2 for p, q in zip(s[:3], c[:3], strict=True)]
        if gas.shape[0]:
            gas = jax.lax.map(lambda g: carry(g, *mean, k / air.prandtl, air.size, dt), gas)
            gas = (gas + dt * sources) * keep
        fast = jnp.stack([jnp.abs(q).max() for q in c[:3]]).max()
        return (*c, gas), (star, fast)

    return jax.lax.scan(one, state, None, length=steps)
