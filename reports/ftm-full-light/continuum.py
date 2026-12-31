"""The faint haze of absorption that water vapour adds between its lines: the MT_CKD
continuum, version 4.3 (Mlawer et al. 2012, AER)."""

import jax.numpy as jnp
import numpy as np
import xarray as xr
from air import HERE
from radtrax.atmosphere import ATM_TO_PA


HC_K = 1.4387769  # cm K


def continuum(nu, state):
    """The optical depth of the continuum in each layer, (layers, wavenumbers)."""
    with xr.open_dataset(HERE / "data/absco-ref_wv-mt-ckd.nc") as f:
        read = lambda name: np.interp(nu, f["wavenumbers"].values, f[name].values)
        own, other, power = (
            read("self_absco_ref"),
            read("for_absco_ref"),
            read("self_texp"),
        )
        t0, p0 = float(f["ref_temp"]), float(f["ref_press"]) * 100 / ATM_TO_PA  # K, atm
    t, water = np.asarray(state.t_k)[:, None], np.asarray(state.vmr["H2O"])[:, None]
    dense = np.asarray(state.p_pa)[:, None] / ATM_TO_PA / p0 * t0 / t
    # water beside water, which fades with heat, and water beside air: cm2/molecule/cm-1
    pairs = own * (t0 / t) ** power * water * dense + other * (1 - water) * dense
    emitted = nu * np.tanh(
        HC_K * nu / 2 / t
    )  # cm-1: the radiation term that the coefficients leave out
    return jnp.asarray(
        pairs * emitted * np.asarray(state.air_column())[:, None] * water
    )
