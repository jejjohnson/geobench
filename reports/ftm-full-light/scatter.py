"""Light that leaves the straight path: layers of haze by adding and doubling, and
single photons that check them.

Everything is for a satellite straight above, where the direction round the compass
drops out, so one mean over it is enough.
"""

from functools import partial

import jax
import jax.numpy as jnp
import numpy as np


def rayleigh(nm, p_atm=1.0):
    """The scattering depth of the air above a place, and Hansen and Travis' fit to it
    (1974)."""
    um = nm / 1e3
    return p_atm * 0.008569 * um**-4 * (1 + 0.0113 * um**-2 + 0.00013 * um**-4)


def haze_depth(nm, sky):
    """A haze's depth at a wavelength, by Ångström's rule from the one at 550 nm."""
    return sky["depth"] * (nm / 550.0) ** -sky["falls"]


def henyey_greenstein(forward, streams):
    """The moments of a haze that throws light forward with a mean cosine, one more than
    the angles can use."""
    return forward ** np.arange(2 * streams + 1.0)


def mixed(depth, haze, forward, keeps, streams):
    """The share that air and haze together keep of the light they stop, and the moments
    of their mix."""
    air = np.zeros(2 * streams + 1)
    air[0] = 1.0
    if streams > 1:
        air[2] = 0.1  # Rayleigh's law, 3/4 (1 + cos²)
    kept = depth + haze * keeps
    return kept / (depth + haze), (
        depth * air + haze * keeps * henyey_greenstein(forward, streams)
    ) / kept


def legendre(count, x):
    """P_0 … P_{count−1} at x."""
    return np.array(
        [np.polynomial.legendre.legval(x, np.eye(count)[k]) for k in range(count)]
    )


class Angles:
    """The angles that the light may take: n on each side, and with no weight the Sun
    and the satellite."""

    def __init__(self, n, mu0, mu=1.0):
        x, w = np.polynomial.legendre.leggauss(n)
        self.n = n
        self.mu = np.r_[(x + 1) / 2, mu0, mu]  # (n + 2,)
        self.c = np.r_[
            w * (x + 1) / 2, 0.0, 0.0
        ]  # 2 w μ, the weight of a sum over the angles
        k = np.arange(2 * n)
        p = legendre(2 * n, self.mu)
        self.same = np.einsum("k,ki,kj->kij", 2 * k + 1, p, p)  # onwards
        self.back = self.same * ((-1.0) ** k)[:, None, None]  # back


@partial(jax.jit, static_argnames=("doublings",))
def layer(depth, keeps, moments, same, back, mu, c, doublings=16):
    """What one layer sends back, what it passes on in other directions, and what
    goes straight through.

    `depth` is all that it takes from a straight ray, and `keeps` the share of that
    which is scattered. Starts from
    a layer so thin that light is scattered once, and lays it on itself again and again.
    """
    peak = moments[-1]  # the light that is hardly turned counts as not turned (delta-M)
    chi = (moments[:-1] - peak) / (1 - peak)
    depth, keeps = (1 - keeps * peak) * depth, (1 - peak) * keeps / (1 - keeps * peak)
    thin = depth / 2**doublings
    slant = 1 / mu[:, None] + 1 / mu[None, :]
    once = keeps * thin / (4 * mu[:, None] * mu[None, :]) * jnp.exp(-thin * slant / 2)
    R, T = once * jnp.tensordot(chi, back, 1), once * jnp.tensordot(chi, same, 1)

    def double(carry, _):
        R, T, d = carry
        e = jnp.exp(-d / mu)
        D, U = between(R, T, e, R, c)
        return (
            R + e[:, None] * U + (T * c) @ U,
            e[:, None] * D + (T * c) @ D + T * e[None, :],
            2 * d,
        ), None

    (R, T, _), _ = jax.lax.scan(double, (R, T, thin), None, doublings)
    return R, T, jnp.exp(-depth / mu)


def between(R, T, e, below, c):
    """The light between a layer and what lies below it, down and up, after all the
    bounces."""
    Q = (R * c) @ below
    S = jnp.linalg.solve(jnp.eye(len(c)) - Q * c, Q)
    D = T + (S * c) @ T + S * e[None, :]
    return D, (below * c) @ D + below * e[None, :]


def on_top(R, T, e, below, c):
    """What a layer and everything below it send back together."""
    _, U = between(R, T, e, below, c)
    return R + e[:, None] * U + (T * c) @ U


def sky(gas, haze, keeps, moments, angles, *, doublings=16):
    """The three numbers of a hazy sky at each wavenumber: the light that never
    touched the ground, the way down and up, and the share that comes back to the
    ground.

    With a ground that sends a share ρ back in all directions, the satellite sees
    `path + ρ way / (1 − ρ again)`.

    Args:
        gas: The depth of the gases in each layer, from the ground up, (L, G).
        haze: The depth of the haze in each layer, (L,). Layers without any only
            take light away.
        keeps, moments: The haze: the share that it doesn't absorb, and the moments
            of its phase function.
    """
    moments = jnp.asarray(moments)
    same, back, mu, c = (
        jnp.asarray(v) for v in (angles.same, angles.back, angles.mu, angles.c)
    )
    hazy = [i for i in range(len(haze)) if haze[i] > 0]
    clear_above = (
        jnp.asarray(gas[hazy[-1] + 1 :].sum(0)) if hazy else jnp.asarray(gas.sum(0))
    )

    def one(depths, above):
        grounds = [jnp.full((len(mu), len(mu)), r) for r in (0.0, 0.5, 1.0)]
        for i in range(depths.shape[0]):
            total = depths[i] + haze[hazy[0] + i]
            made = layer(
                total,
                keeps * haze[hazy[0] + i] / total,
                moments,
                same,
                back,
                mu,
                c,
                doublings,
            )
            grounds = [on_top(*made, g, c) for g in grounds]
        out = jnp.array([g[-1, -2] for g in grounds])  # from the Sun into the satellite
        return out * jnp.exp(-above * (1 / mu[-1] + 1 / mu[-2]))

    if hazy:
        if hazy[0] != 0 or hazy != list(range(len(hazy))):
            raise ValueError("the haze starts at the ground and has no gaps")
        run = jax.jit(jax.vmap(one))
        parts = [
            np.asarray(run(jnp.asarray(d), a))
            for d, a in zip(
                np.array_split(gas[hazy].T, 1 + gas.shape[1] // 2000),
                np.array_split(clear_above, 1 + gas.shape[1] // 2000),
                strict=True,
            )
        ]
        black, half, white = np.concatenate(parts).T
    else:
        t = np.exp(-np.asarray(clear_above) * float(1 / mu[-1] + 1 / mu[-2]))
        black, half, white = 0 * t, t / 2, t
    a, b = half - black, white - black  # way/2/(1 − s/2) and way/(1 − s)
    dark = (
        b < 1e-9
    )  # no light comes back from the ground, so nothing can be said about its bounces
    again = np.where(dark, 0.0, (b - 2 * a) / np.where(dark, 1.0, b - a))
    return dict(path=black, way=b * (1 - again), again=again)


def seen(parts, ground):
    """The light that the satellite sees over a ground, as the reflectance of the ground
    under no air."""
    return parts["path"] + ground * parts["way"] / (1 - ground * parts["again"])


def turn(direction, cosine, angle):
    """Directions turned by an angle, with a random one round the old direction."""
    x, y, z = direction
    s = np.sqrt(np.maximum(1 - cosine**2, 0))
    flat = np.sqrt(np.maximum(1 - z**2, 1e-12))
    ca, sa = np.cos(angle), np.sin(angle)
    upright = np.abs(z) > 1 - 1e-9
    nx = np.where(upright, s * ca, s * (x * z * ca - y * sa) / flat + x * cosine)
    ny = np.where(upright, s * sa, s * (y * z * ca + x * sa) / flat + y * cosine)
    nz = np.where(upright, np.sign(z) * cosine, -s * ca * flat + z * cosine)
    return nx, ny, nz


def photons(rng, count, bounces, depth, keeps, forward, top, ground, mu0, shown=0):
    """Photons through one even layer of haze over a flat ground. At each turn the
    chance to go straight up to the satellite is counted.

    Returns the light of each count, the length of its way inside the layer (km),
    whether it had touched the ground, and
    the ways of the first few photons.
    """
    henyey = lambda cos: (1 - forward**2) / (1 + forward**2 - 2 * forward * cos) ** 1.5
    x, z = (
        np.zeros(count),
        np.full(count, top),
    )  # km, along the Sun and up; the third direction does not matter
    d = (np.full(count, np.sqrt(1 - mu0**2)), np.zeros(count), np.full(count, -mu0))
    weight, length, landed = np.ones(count), np.zeros(count), np.zeros(count, bool)
    km = depth / top  # depth in one km
    light, ways, touched = [], [], []
    trail = [
        [(float(-0.8 * d[0][i] / mu0), float(top + 0.8)), (0.0, float(top))]
        for i in range(shown)
    ]
    alive = np.ones(count, bool)
    for _ in range(bounces):
        step = rng.exponential(size=count) / km
        out = np.where(
            d[2] < 0, z / np.maximum(-d[2], 1e-12), (top - z) / np.maximum(d[2], 1e-12)
        )
        hit = step >= out
        step = np.minimum(step, out)
        here = (x + step * d[0], z + step * d[2])
        for i in range(shown):
            if alive[i]:
                trail[i].append((float(here[0][i]), float(here[1][i])))
        x, z = np.where(alive, here[0], x), np.where(alive, here[1], z)
        length = np.where(alive, length + step, length)
        gone = hit & (d[2] > 0)
        for i in np.flatnonzero(gone[:shown] & alive[:shown]):
            trail[i].append(
                (float(x[i] + 0.8 * d[0][i] / max(d[2][i], 0.2)), float(top + 0.8))
            )
        alive &= ~gone
        soil = alive & hit
        air = alive & ~hit
        landed |= soil
        # the chance to go straight up from here, and to get out: a flat ground sends
        # 1/π of its light there, haze its phase function
        up = np.where(
            soil, weight * ground, weight * keeps * henyey(d[2]) / 4
        ) * np.exp(-km * (top - z))
        at = np.flatnonzero(soil | air)
        light.append(up[at])
        ways.append((length + top - z)[at])
        touched.append(landed[at])
        weight = np.where(soil, weight * ground, np.where(air, weight * keeps, weight))
        u, a = rng.uniform(size=count), rng.uniform(0, 2 * np.pi, count)
        cos = (
            1 + forward**2 - ((1 - forward**2) / (1 - forward + 2 * forward * u)) ** 2
        ) / (2 * forward)
        turned = turn(d, cos, a)
        up_z = np.sqrt(rng.uniform(size=count))
        flat = np.sqrt(1 - up_z**2)
        d = tuple(
            np.where(soil, s, np.where(air, t, o))
            for s, t, o in zip(
                (flat * np.cos(a), flat * np.sin(a), up_z), turned, d, strict=True
            )
        )
    return (
        np.concatenate(light) / count,
        np.concatenate(ways),
        np.concatenate(touched),
        trail,
    )
