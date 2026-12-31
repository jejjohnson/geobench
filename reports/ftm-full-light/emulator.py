"""The full model for a pixel in six numbers, and a small network that copies it, values
and slopes."""

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import optax
from air import METHANE, Bands, layer, merged, opacity, standard
from fit_slab_or_layers import ppm_m
from radtrax.atmosphere import ATM_TO_PA, AVOGADRO_PER_MOL, CM2_PER_M2, ViewingGeometry
from radtrax.spectroscopy import CrossSectionTable, TableOpacity

from geobench.tutorials.settings import read_settings


CONFIG = read_settings(__file__)
BOX = CONFIG["box"]
NAMES = list(BOX)
LOW, HIGH = (np.array([BOX[n][i] for n in NAMES]) for i in (0, 1))
CH = CONFIG["channels"]
CENTRES = np.arange(*CH["centre"], CH["step"])  # nm


class Pixel(eqx.Module):
    """The six numbers of a pixel in, −ln of the light that the air leaves in each
    channel out."""

    opacity: TableOpacity
    share: jax.Array
    p: jax.Array  # of each layer, over the pressure of the ground
    t: jax.Array
    air: jax.Array  # molecules/cm2, at 1 atm
    vmr: dict
    unit: float  # kg m-2 in 1 ppm m

    def __call__(self, x):
        plume, methane, water, warmer, pressure, sun = x
        n = self.air * pressure
        gases = self.vmr | {
            "CH4": self.vmr["CH4"] * methane,
            "H2O": self.vmr["H2O"] * water,
        }
        state = layer(self.p * pressure, self.t + warmer, n, gases)
        # the plume lies in the air at the ground: the share of the molecules that it
        # adds to the lowest layer
        added = plume * self.unit * AVOGADRO_PER_MOL / CM2_PER_M2 / METHANE
        gases["CH4"] = state.vmr["CH4"].at[0].add(added / state.air_column()[0])
        depth = self.opacity(state.with_vmr("CH4", gases["CH4"])).sum(0)
        air_mass = ViewingGeometry.from_angles(sun, 0.0).air_mass()
        return -jnp.log(self.share @ jnp.exp(-air_mass * depth))


def pixel():
    """The model, with the wavenumbers that the channels see."""
    table = opacity("long")
    nu = np.asarray(table.nu_cm)
    used = np.flatnonzero(
        (nu > 1e7 / (CENTRES[-1] + 3 * CH["width"]))
        & (nu < 1e7 / (CENTRES[0] - 3 * CH["width"]))
    )
    cut = slice(used[0], used[-1] + 1)
    tables = {
        g: CrossSectionTable(t.log_p_pa, t.t_k, t.sigma_cm2[..., cut])
        for g, t in table.tables.items()
    }
    bands = Bands(nu[cut], [dict(centre=c, width=CH["width"]) for c in CENTRES])
    whole = standard()
    few = merged(whole, CONFIG["layers"])
    ground = 1.0  # atm: the standard atmosphere's
    return Pixel(
        TableOpacity(table.nu_cm[cut], tables),
        jnp.asarray(bands.share),
        few.p_pa / ATM_TO_PA / ground,
        few.t_k,
        few.air_column(),
        dict(few.vmr),
        ppm_m(whole),
    )


def scaled(x):
    """The six numbers on −1 … 1."""
    return 2 * (x - LOW) / (HIGH - LOW) - 1


class Copy(eqx.Module):
    """A small network with the mean and the spread of what it learned from."""

    net: eqx.nn.MLP
    mean: jax.Array
    spread: jax.Array

    def __call__(self, x):
        return self.mean + self.spread * self.net(scaled(x))


def train(x, y, slopes, *, weight, width, depth, steps, rate, seed):
    """Fit a copy to values y (N, B) and, with a weight, to slopes (N, B, 6) of the
    model."""
    mean, spread = jnp.asarray(y.mean(0)), jnp.asarray(y.std(0))
    u, v = jnp.asarray(scaled(x)), jnp.asarray((y - y.mean(0)) / y.std(0))
    s = jnp.asarray(slopes * (HIGH - LOW) / 2 / y.std(0)[:, None])
    net = eqx.nn.MLP(
        x.shape[1], y.shape[1], width, depth, jnp.tanh, key=jax.random.key(seed)
    )
    arrays, rest = eqx.partition(net, eqx.is_array)
    # a slope counts by the size it has in the runs, so that the plume's is heard beside
    # the Sun's
    size = jnp.sqrt(jnp.mean(s**2, axis=0))

    def loss(arrays):
        net = eqx.combine(arrays, rest)
        miss = jnp.mean((jax.vmap(net)(u) - v) ** 2)
        if weight == 0:
            return miss
        return miss + weight * jnp.mean(
            ((jax.vmap(jax.jacfwd(net))(u) - s) / size) ** 2
        )

    tool = optax.adam(optax.cosine_decay_schedule(rate, steps))

    @jax.jit
    def run(arrays, state):
        def step(carry, _):
            arrays, state = carry
            value, slope = jax.value_and_grad(loss)(arrays)
            change, state = tool.update(slope, state)
            return (optax.apply_updates(arrays, change), state), value

        return jax.lax.scan(step, (arrays, state), None, steps)

    (arrays, _), losses = run(arrays, tool.init(arrays))
    return Copy(eqx.combine(arrays, rest), mean, spread), np.asarray(losses)
