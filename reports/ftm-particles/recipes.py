"""Three recipes for the gusts over a plain, and particles that take tracerax's steps."""

from functools import partial

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
from geophysix.surface_layer import heat_gradient, momentum_correction
from plumax.lagrangian import HannaTurbulence
from tracerax.advect import Walls, displacement_step, langevin_step
from tracerax.particles import at_point, with_turbulent_velocity

from geobench.tutorials.settings import read_settings


CONFIG = read_settings(__file__)
GROUND, ROUGH, KAPPA = CONFIG["ground"], CONFIG["roughness"], CONFIG["law"]["kappa"]


class Recipe(eqx.Module):
    """σ(z) and τ(z) over a plain. σ is plumax's, after Hanna, for every recipe, so that
    only the memory of the gusts up and down differs.

    - "plumax": its memory as it is. By day 0.15 h / σ_w at every height.
    - "flexpart": as FLEXPART writes Hanna's, by day shorter near the ground, and never
      less than half a minute.
    - "law": τ_w = K / σ_w², with the mixing of the surface layer, K = κ u* z / (S φ_h),
      and by day no longer than plumax's.
    """

    star: jax.Array
    inverse: jax.Array
    height: jax.Array
    lift: jax.Array  # w*
    schmidt: jax.Array
    kind: str = eqx.field(static=True)

    def hanna(self):
        length = jnp.where(self.inverse == 0, 0.0, 1 / jnp.where(self.inverse == 0, 1.0, self.inverse))
        return HannaTurbulence(self.star, self.height, length, self.lift, z_floor=GROUND)

    def at(self, z):
        size, memory = self.hanna().at(z)
        up = memory[..., 2]
        s, high = size[..., 2], jnp.clip(z / self.height, 1e-6, 1.0)
        if self.kind == "law":
            left = jnp.maximum(1 - high, CONFIG["law"]["top"])
            mixing = KAPPA * self.star * z * left / heat_gradient(z * self.inverse)
            # aloft a day's gusts are as big as its air, and Hanna's memory is the shorter
            longest = jnp.where(self.inverse < 0, up, jnp.inf)
            up = jnp.minimum(mixing / self.schmidt / s**2, longest)
        elif self.kind == "flexpart":
            length = 1 / jnp.maximum(-self.inverse, 1e-9)
            low = 0.1 * z / (s * (0.55 - 0.38 * jnp.minimum(z / length, 1.0)))
            aloft = 0.15 * self.height / s * -jnp.expm1(-5 * high)
            day = jnp.where(z < length, low, jnp.where(high < 0.1, 0.59 * z / s, aloft))
            up = jnp.where(-self.inverse * self.height >= 1, day, up)
            up = jnp.maximum(up, CONFIG["flexpart"]["least"])
        return size, memory.at[..., 2].set(up)

    def wind(self, z):
        """U(z) by Monin and Obukhov's law   [m/s]."""
        law = jnp.log(z / ROUGH) - momentum_correction(z * self.inverse)
        return self.star / KAPPA * law


class Mixing(eqx.Module):
    """K = σ² τ, for a walk without a memory."""

    recipe: Recipe

    def at(self, t, place):
        size, memory = self.recipe.at(place[:, 2])
        return size**2 * memory


class Blind(eqx.Module):
    """A recipe or a mixing that hides how it changes with height: no drift."""

    inner: eqx.Module

    def at(self, *where):
        return jax.tree.map(jax.lax.stop_gradient, self.inner.at(*where))


def recipe(kind, star, inverse, schmidt=1.0, top=None):
    """The recipe in the air of one release: u*, 1/L, and a height that is guessed."""
    if abs(inverse) < CONFIG["steady"]:
        inverse = CONFIG["steady"]
    night = CONFIG["night"]
    if inverse < 0:
        height = top or CONFIG["day"]
        lift = star * (-height * inverse / KAPPA) ** (1 / 3)
    else:
        height = np.clip(night["share"] * np.sqrt(star / inverse / night["coriolis"]), night["least"], CONFIG["day"])
        lift = 0.0
    numbers = [jnp.asarray(float(v)) for v in (star, inverse, height, lift, schmidt)]
    return Recipe(*numbers, kind=kind)


def move(state, air, wind, step, noise, walks, drift, walls):
    """One step of each particle: with a memory, or as a walk."""
    shown = lambda m: m if drift else Blind(m)
    if walks:
        start = jnp.zeros(state.n_particles)
        return displacement_step(state, wind, shown(Mixing(air)), start, step, noise, walls=walls)
    return langevin_step(state, wind, shown(air), step, noise, walls=walls)


def stride(air, z, walks=False):
    """A step that is short against the memory at its height, and for a walk, which has
    none, short enough to move by a small share of the height   [s]."""
    rule = CONFIG["step"]
    size, memory = air.at(z)
    step = rule["share"] * memory[..., 2]
    if walks:
        # √(2 K Δt) = hop z
        mixing = size[..., 2] ** 2 * memory[..., 2]
        step = jnp.minimum(step, (rule["hop"] * z) ** 2 / (2 * mixing))
    return jnp.clip(step, rule["least"], rule["most"])


def release(air, key, count, height):
    state = at_point(jnp.array([0.0, 0.0, height]), count)
    return with_turbulent_velocity(state, air, key=key)


@partial(jax.jit, static_argnames=("count", "most", "walks"))
def to_arcs(air, key, height, arcs, count, most, walks=False):
    """Let particles go at the pipe and follow each to the last arc.

    Returns the height and the place beside the line at which each crosses each arc, NaN
    for one that hasn't come there after `most` steps."""
    first, rest = jax.random.split(key)
    walls = Walls(bottom=GROUND, top=air.height)
    state = release(air, first, count, height)
    crossed = jnp.full((2, len(arcs), count), jnp.nan)

    def go(carry):
        state, crossed, k = carry
        old = state.position
        blow = jnp.zeros_like(old).at[:, 0].set(air.wind(old[:, 2]))
        noise = jax.random.normal(jax.random.fold_in(rest, k), old.shape)
        step = stride(air, old[:, 2], walks)
        # no gusts along the wind: an arc is crossed once
        state = move(state, air, blow, step, noise, walks, True, walls)
        ahead = old[:, 0] + blow[:, 0] * step
        new = state.position.at[:, 0].set(ahead)
        state = eqx.tree_at(lambda s: s.position, state, new)
        share = (arcs[:, None] - old[:, 0]) / (new[:, 0] - old[:, 0])
        hit = (share > 0) & (share <= 1)
        for i, axis in enumerate((2, 1)):
            at = old[:, axis] + share * (new[:, axis] - old[:, axis])
            crossed = crossed.at[i].set(jnp.where(hit, at, crossed[i]))
        return state, crossed, k + 1

    late = lambda state: (state.position[:, 0] < arcs[-1]).mean()
    on = lambda c: (c[2] < most) & (late(c[0]) > CONFIG["late"])
    _, crossed, _ = jax.lax.while_loop(on, go, (state, crossed, 0))
    return crossed
