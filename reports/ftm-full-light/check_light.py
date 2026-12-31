"""Checks of the numbers of chapter 9 against other ways to them. Run by hand, in under
a minute; it stops at the first that fails."""

import time

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import xarray as xr
from air import HERE, Bands, layer, opacity, standard
from continuum import continuum
from emulator import CONFIG as MODEL, pixel
from figures import fit
from scatter import Angles, henyey_greenstein, layer as hazy


def close(what, gap, within):
    print(f"{what}: {gap:.1e} apart")
    if not gap < within:
        raise AssertionError(what)


# 1. A band on a grid that is twice as coarse: the steps of the table don't matter.
air = standard(["CH4"])
table = opacity("long", ["CH4"])
nu, depth = np.asarray(table.nu_cm), np.asarray(table(air)).sum(0)
band = [dict(centre=2317.0, width=8.5)]
fine, coarse = (1 - Bands(nu[::s], band)(np.exp(-depth[::s])) for s in (1, 2))
close("a coarser grid", float(np.abs(fine / coarse - 1).max()), 2e-3)

# 2. The continuum of water at the pressure and the heat that it is tabled for.
share, molecules, colour = 0.01, 1e25, 4300.0
wet = layer(1013 / 1013.25, 296.0, molecules, {"H2O": share})
with xr.open_dataset(HERE / "data/absco-ref_wv-mt-ckd.nc") as f:
    at = f.sel(wavenumbers=colour)
    pairs = float(at.self_absco_ref) * share + float(at.for_absco_ref) * (1 - share)
ours = float(continuum(np.array([colour]), wet)[0, 0])
close("the continuum", abs(ours / (pairs * colour * molecules * share) - 1), 1e-6)

# 3. A haze that absorbs nothing sends every photon back or on.
angles = Angles(8, 0.8)
moments = henyey_greenstein(0.7, 8)
parts = (
    jnp.asarray(v) for v in (moments, angles.same, angles.back, angles.mu, angles.c)
)
back, on, straight = hazy(0.5, 1.0, *parts)
kept = np.asarray((angles.c[:, None] * (back + on)).sum(0) + straight)
close("the photons of a white haze", float(np.abs(kept[:9] - 1).max()), 1e-4)

# 4. The copy, worked out as the page does it, against the model.
f = fit("emulator")
net, low, high = f["weights"]["slopes"], np.array(f["low"]), np.array(f["high"])
layers = [(jnp.asarray(one["w"]), jnp.asarray(one["b"])) for one in net["layers"]]
mean, spread = jnp.asarray(net["mean"]), jnp.asarray(net["spread"])


@jax.jit
def copy(x):  # (N, 6) -> (N, 11)
    h = 2 * (x - low) / (high - low) - 1
    for i, (w, b) in enumerate(layers):
        h = h @ w.T + b
        h = jnp.tanh(h) if i < len(layers) - 1 else h
    return mean + spread * h


runs = np.load(HERE / "fits/runs.npz")
first = MODEL["runs"]["train"]
x, y = runs["x"][first : first + 100], runs["y"][first : first + 100]
gap = float(np.median(np.abs(np.asarray(copy(x)) - y)))
close("the copy and the model at states it hasn't seen", gap, 1e-3)

# 5. What they cost, on the machine that runs this.
model = pixel()


def both(model, x):
    y, push = jax.linearize(model, x)
    return y, jax.vmap(push)(jnp.eye(len(x))).T


def seconds(function, *inputs, times=20):
    jax.block_until_ready(function(*inputs))
    each = []
    for _ in range(times):
        start = time.perf_counter()
        jax.block_until_ready(function(*inputs))
        each.append(time.perf_counter() - start)
    return float(np.median(each))


one = jnp.asarray(x[0])
slow = seconds(eqx.filter_jit(lambda m, x: m(x)), model, one)
slopes = seconds(eqx.filter_jit(both), model, one)
many = jnp.tile(one, (100_000, 1))
quick = seconds(copy, many) / len(many)
print(f"a run of the model: {1e3 * slow:.0f} ms, with its slopes {1e3 * slopes:.0f} ms")
print(f"the copy: {1e6 * quick:.2f} µs, {slow / quick:,.0f} times faster")
