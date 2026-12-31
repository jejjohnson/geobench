"""The column of air of the chapter: the US standard atmosphere, the partition sums of its gases, and the continuum of water."""

from pathlib import Path

import hapi
import jax
import jax.numpy as jnp
import numpy as np
import xarray as xr
from lines import (
    C2,
    T_REF,
    as_lines,
    cross_section,
    pressure_width,
    read_records,
    speed_width,
    strength,
)
from radtrax.atmosphere.afgl import afgl_us_standard

from geobench.tutorials.settings import read_settings


HERE = Path(__file__).parent
AIR = read_settings(__file__)
ATM = 101325.0  # Pa
NUMBER = dict(H2O=1, CO2=2, N2O=4, CO=5, CH4=6)  # HITRAN's
KELVIN = np.arange(150.0, 351.0)
CONTINUUM = HERE / "continuum/absco-ref_wv-mt-ckd.nc"


def atmosphere():
    """The layers, from the ground up, with the methane and carbon dioxide of today."""
    air = afgl_us_standard(
        z_top_km=AIR["top"], gases=["CH4", "H2O", "CO2", "N2O", "CO"]
    )
    for gas, share in AIR["today"].items():
        air = air.with_vmr(gas, share)
    return air


def heights(air):
    """The height of the middle of each layer, km."""
    top = np.cumsum(np.asarray(air.dz_m))
    return (top - np.asarray(air.dz_m) / 2) / 1e3


def gas_lines(gas, low, high, weakest=0.0):
    """The lines of a gas between two wavenumbers, and the mass and the partition sums of the isotopologue of each."""
    table = read_records(HERE / "lines" / f"{gas}.data", low, high)
    table = {k: v[table["strength"] >= weakest] for k, v in table.items()}
    kinds = range(1, 1 + max(table["isotopologue"]))
    row = table["isotopologue"] - 1
    mass = np.array([hapi.ISO[NUMBER[gas], i][3] for i in kinds])
    sums = np.array([hapi.partitionSum(NUMBER[gas], i, list(KELVIN)) for i in kinds])
    return table, as_lines(table), mass[row], (jnp.asarray(sums), row)


def q_ratio(sums, t):
    """Q(296 K) / Q(T) of each line."""
    table, row = sums
    at = jax.vmap(lambda q, x: jnp.interp(x, KELVIN, q), (0, None))
    return (at(table, T_REF) / at(table, t))[row]


def sigma_at(nu, gas, t, p, own=0.0, **settings):
    """The cross-section of what `gas_lines` returned, at one temperature and pressure [atm]."""
    _, lines, mass, sums = gas
    return cross_section(nu, lines, t, p, mass, q_ratio(sums, t), own, **settings)


def widths(gas, own, t, p):
    """Where each line is, how strong and how wide, at one temperature and pressure."""
    _, lines, mass, sums = gas
    centre = lines.nu + lines.delta_air * p * (1 - own)
    return [
        np.asarray(v)
        for v in (
            centre,
            strength(lines, t, q_ratio(sums, t)),
            speed_width(centre, t, mass),
            pressure_width(lines, t, p, own),
        )
    ]


def continuum(nu, t, p, water):
    """What MT_CKD adds to the lines of water: from water meeting water, and water meeting air, cm2/molecule. `p` in atm, `water` is its share."""
    data = xr.open_dataset(CONTINUUM)
    at = data.wavenumbers.values
    near = (at > float(nu.min()) - 30) & (at < float(nu.max()) + 30)
    at, own, air, power = (
        jnp.asarray(v[near])
        for v in (
            at,
            data.self_absco_ref.values,
            data.for_absco_ref.values,
            data.self_texp.values,
        )
    )
    dense = p * ATM / 100 / float(data.ref_press) * T_REF / t
    light = at * jnp.tanh(C2 * at / (2 * t))
    own = own * (T_REF / t) ** power * water * dense * light
    air = air * (1 - water) * dense * light
    return tuple(jnp.interp(nu, at, k) for k in (own, air))
