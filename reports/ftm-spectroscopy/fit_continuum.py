"""What tutorial 7.3 says about the absorption between the lines of water.

PYTHONPATH=../../src uv run python fit_continuum.py
"""

import json

import jax.numpy as jnp
import numpy as np
from column import ATM, HERE, atmosphere, continuum, gas_lines, widths
from fit_backwards import PATH, scene
from radtrax.spectroscopy import TableOpacity, load_table

from geobench.tutorials.settings import read_settings


ASKED = read_settings(__file__)
WING = 25.0


def between(nu, air, wetter):
    """The optical depth of the continuum straight up: water meeting water, and water meeting air."""
    own, other = 0.0, 0.0
    water = air.vmr["H2O"] * wetter
    for t, p, n, w in zip(
        air.t_k, air.p_pa / ATM, air.air_column(), water, strict=True
    ):
        a, b = continuum(jnp.asarray(nu), t, p, w)
        own, other = own + n * w * a, other + n * w * b
    return np.asarray(own), np.asarray(other)


def pedestal(nu, gas, air, wetter):
    """What lies under the lines of water out to 25 cm-1, and that MT_CKD counts as continuum."""
    total = np.zeros_like(nu)
    for t, p, n, w in zip(
        air.t_k, air.p_pa / ATM, air.air_column(), air.vmr["H2O"] * wetter, strict=True
    ):
        centre, size, _, gamma = widths(gas, float(w), float(t), float(p))
        at_end = size * gamma / np.pi / (WING**2 + gamma**2)
        grown = np.concatenate([[0.0], np.cumsum(at_end[np.argsort(centre)])])
        ends = np.searchsorted(np.sort(centre), [nu - WING, nu + WING])
        total += float(n * w) * (grown[ends[1]] - grown[ends[0]])
    return total


if __name__ == "__main__":
    air = atmosphere()
    tables = {g: load_table(g, cache_dir=HERE / "tables") for g in ("CH4", "H2O")}
    out = {}
    for name, (low, high) in ASKED["windows"].items():
        nu, pixels, sees = scene(low, high)
        first = int(round((nu[0] - 4000) / 0.01))
        nu = 4000 + 0.01 * (first + np.arange(nu.size))
        cut = {
            g: t.isel(wavenumber=slice(first, first + nu.size)).load()
            for g, t in tables.items()
        }
        depth = {
            g: np.asarray(TableOpacity.from_datasets({g: t})(air).sum(0))
            for g, t in cut.items()
        }
        water = gas_lines("H2O", nu[0] - 25, nu[-1] + 25)
        x = np.linspace(-1, 1, len(pixels))
        rows = {}
        for kind, wetter in ASKED["wet"].items():
            own, other = between(nu, air, wetter)
            under = pedestal(nu, water, air, wetter)
            lines = depth["CH4"] + wetter * depth["H2O"]
            plain, real = (
                sees @ np.exp(-PATH * d) for d in (lines, lines + own + other - under)
            )
            by_gas = sees @ (-PATH * depth["CH4"] * np.exp(-PATH * lines))
            by_water = sees @ (-PATH * wetter * depth["H2O"] * np.exp(-PATH * lines))
            bias = []
            for bends in ASKED["bends"]:
                ground = np.stack([x**k * plain for k in range(bends + 1)], 1)
                H = np.column_stack([by_gas, by_water, ground])
                bias.append(float(np.linalg.lstsq(H, real - plain, rcond=None)[0][0]))
            rows[kind] = dict(
                own=float(PATH * own.mean()),
                other=float(PATH * other.mean()),
                under=float(PATH * under.mean()),
                taken=float(1 - np.exp(-PATH * (own + other)).mean()),
                slant=float(np.ptp(1 - np.exp(-PATH * (own + other)))),
                lines=float(1 - np.exp(-PATH * wetter * depth["H2O"]).mean()),
                methane=float(1 - np.exp(-PATH * depth["CH4"]).mean()),
                bias=bias,
            )
        out[name] = rows
    wide = np.arange(4000.0, 6500.0, ASKED["mean"]) + ASKED["mean"] / 2
    whole = {
        k: [(1 - np.exp(-PATH * v)).tolist() for v in between(wide, air, w)]
        for k, w in ASKED["wet"].items()
    }
    every = int(round(ASKED["mean"] / 0.01))
    lines = {}
    for g, t in tables.items():
        d = np.asarray(TableOpacity.from_datasets({g: t.load()})(air).sum(0))
        lines[g] = (1 - np.exp(-PATH * d)).reshape(-1, every).mean(1).tolist()
    out = dict(windows=out, nu=wide.tolist(), whole=whole, lines=lines)
    (HERE / "fits/continuum.json").write_text(json.dumps(out))
    print(json.dumps(out["windows"], indent=1))
