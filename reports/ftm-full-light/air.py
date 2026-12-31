"""The air of chapter 9: the standard atmosphere in layers, what each layer takes from
the light, and the bands."""

import json
from pathlib import Path

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import xarray as xr
from geophysix.constants import CH4, H2O
from radtrax.atmosphere import (
    ATM_TO_PA,
    AVOGADRO_PER_MOL,
    CM2_PER_M2,
    AtmosphericState,
    afgl_us_standard,
)
from radtrax.geo import sentinel2_srf
from radtrax.instrument import SpectralResponseFunction
from radtrax.spectroscopy import TableOpacity

from geobench.tutorials.settings import read_settings


jax.config.update("jax_enable_x64", True)
HERE = Path(__file__).resolve().parent
CONFIG = read_settings(__file__)
GASES = read_settings(HERE / "cut_tables.py")["gases"]
METHANE, WATER = CH4.molar_mass, H2O.molar_mass  # kg mol-1


def standard(gases=("CH4", "H2O", "CO2", "N2O", "CO"), ch4=CONFIG["ch4"]):
    """The AFGL US standard atmosphere, 49 layers from the ground up, with today's
    methane and carbon dioxide."""
    state = afgl_us_standard(gases=gases)
    if "CH4" in gases:
        state = state.with_vmr("CH4", ch4)
    return state.with_vmr("CO2", CONFIG["co2"]) if "CO2" in gases else state


def opacity(window, gases=None):
    """radtrax's tables of a window, cm-1."""
    return TableOpacity.from_datasets(
        {
            g: xr.open_dataset(HERE / f"data/{window}_{g}.nc")
            for g in gases or GASES[window]
        }
    )


def layer(p_atm, t_k, columns, vmr):
    """Layers at given pressures and temperatures, with a column of air each,
    molecules/cm², and their gases."""
    p, t, n = (jnp.atleast_1d(jnp.asarray(v, float)) for v in (p_atm, t_k, columns))
    gases = {
        g: jnp.broadcast_to(jnp.asarray(v, float), p.shape) for g, v in vmr.items()
    }
    one = AtmosphericState(
        p_pa=p * ATM_TO_PA,
        t_k=t,
        z_m=jnp.zeros_like(p),
        dz_m=jnp.ones_like(p),
        vmr=gases,
    )
    dz = n / one.air_column()  # m, so that the layer holds its molecules
    return AtmosphericState(
        p_pa=one.p_pa, t_k=t, z_m=jnp.cumsum(dz) - dz / 2, dz_m=dz, vmr=gases
    )


def merged(state, count):
    """The same air and gases in `count` layers of about equal weight, each at its mean
    pressure and temperature."""
    n = np.asarray(state.air_column())
    part = np.minimum(((np.cumsum(n) - n / 2) / n.sum() * count).astype(int), count - 1)
    total = np.bincount(part, n, count)
    mean = lambda v: np.bincount(part, n * np.asarray(v), count) / total
    return layer(
        mean(state.p_pa) / ATM_TO_PA,
        mean(state.t_k),
        total,
        {g: mean(v) for g, v in state.vmr.items()},
    )


def slab(state, p_atm=CONFIG["slab"]["pressure"], t_k=CONFIG["slab"]["temperature"]):
    """All the air and gases in one layer at one pressure and temperature."""
    one = merged(state, 1)
    return layer(p_atm, t_k, one.air_column(), one.vmr)


def warm(state, by):
    """The same molecules in every layer, warmer by some K. Warm air takes more room."""
    hot = state.t_k + by
    return eqx.tree_at(
        lambda s: (s.t_k, s.dz_m), state, (hot, state.dz_m * hot / state.t_k)
    )


def kilograms(state):
    """The methane of each layer, kg m-2."""
    return (
        np.asarray(state.air_column() * state.vmr["CH4"])
        * CM2_PER_M2
        / AVOGADRO_PER_MOL
        * METHANE
    )


class Bands:
    """Response curves on a window's wavenumbers, a row each that adds up to one."""

    def __init__(self, nu, bands):
        nu = np.asarray(nu)
        wavelength = 1e7 / nu[::-1]
        rows = []
        for b in bands:
            if "srf" in b:
                rows.append(
                    np.asarray(
                        sentinel2_srf(
                            wavelengths_hr_nm=wavelength,
                            bands=(b["srf"][1],),
                            satellite=b["srf"][0],
                        ).matrix
                    )[0]
                )
            else:
                sensor = SpectralResponseFunction(
                    wavelength,
                    np.array([b["centre"]]),
                    np.array([b["width"]]),
                    ("band",),
                )
                rows.append(np.asarray(sensor.matrix)[0])
        rows = np.array(rows)
        self.share = (rows / rows.sum(axis=1, keepdims=True))[
            :, ::-1
        ]  # as the wavenumbers go

    def __call__(self, light):
        """The mean of the light over each band, the last axis the wavenumbers."""
        return np.asarray(light) @ self.share.T


def save(name, values):
    """Write `fits/<name>.json`."""
    (HERE / "fits").mkdir(exist_ok=True)
    (HERE / f"fits/{name}.json").write_text(
        json.dumps(values, indent=1, allow_nan=False)
    )
