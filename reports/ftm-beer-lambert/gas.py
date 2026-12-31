"""The gas of chapter 8: methane's cross-sections in one slab, the bands, and the units."""

import json
from pathlib import Path

import numpy as np
import xarray as xr
from geophysix.constants import CH4
from plumax.obs import ppm_m_to_column_mass
from radtrax.atmosphere import DRY_AIR_MOLAR_MASS_KG_PER_MOL, STANDARD_GRAVITY_M_PER_S2
from radtrax.atmosphere.gas import AVOGADRO_PER_MOL
from radtrax.instrument.srf import SpectralResponseFunction
from radtrax.slab import number_density_cm3

from geobench.tutorials.settings import read_settings


HERE = Path(__file__).parent
CONFIG = read_settings(__file__)
METHANE = CH4.molar_mass  # kg mol-1
SLAB = CONFIG["slab"]
AIR = CONFIG["surface_pressure"] / STANDARD_GRAVITY_M_PER_S2 / DRY_AIR_MOLAR_MASS_KG_PER_MOL  # mol m-2
PRESENT = CONFIG["vmr"] * AIR * METHANE  # X_0, kg m-2
PPM_M = float(
    ppm_m_to_column_mass(
        1.0, pressure_pa=CONFIG["surface_pressure"], temperature_k=SLAB["temperature"]
    )
)  # kg m-2 in one ppm m, in the air of the slab
# How much air of the slab holds the molecules of the whole column, which is how radtrax asks for it, cm.
PATH = AIR * AVOGADRO_PER_MOL / 1e4 / number_density_cm3(SLAB["pressure"], SLAB["temperature"])


def table():
    """The cross-sections σ(ν), cm² a molecule, at the temperature and the pressure of the slab."""
    return xr.open_dataset(HERE / "fits/table.nc")


def absorption(kept):
    """The wavenumbers, cm-1, and k(ν) of the slab, m² kg-1."""
    one = kept.absorption_cross_section.sel(**SLAB).to_numpy()
    return kept.wavenumber.to_numpy(), one * AVOGADRO_PER_MOL / 1e4 / METHANE


class Band:
    """The mean transmittance of a Gaussian band against the slant column S = A X, kg m-2."""

    def __init__(self, nu, k, band):
        wavelength = np.linspace(1e7 / nu[-1], 1e7 / nu[0], nu.size)  # nm
        self.sensor = SpectralResponseFunction(
            wavelength, np.array([band["centre"]]), np.array([band["width"]]), ("band",)
        )
        share = self.sensor.matrix[0]
        kept = share > 1e-9 * share.max()
        self.share = share[kept] / share[kept].sum()
        self.k = np.interp(wavelength[kept], 1e7 / nu[::-1], k[::-1])

    def light(self, slant):
        """The mean of exp(-k S) over the band."""
        slant = np.asarray(slant, float)
        parts = np.array_split(slant.ravel(), 1 + slant.size // 256)
        return np.concatenate(
            [np.exp(-np.outer(s, self.k)) @ self.share for s in parts]
        ).reshape(slant.shape)

    def mean(self, slant=0.0, power=1):
        """The mean of k to a power, weighted by the light that is left after S."""
        left = self.share * np.exp(-self.k * slant)
        return float(left @ self.k**power / left.sum())


def slant_axis():
    """The axis of the band's table, kg m-2: dense near zero, where the curve bends most."""
    most, count = CONFIG["slant"]["most"], CONFIG["slant"]["count"]
    return most * np.linspace(0, 1, count) ** 3


def save(name, values):
    """Write `fits/<name>.json`."""
    (HERE / "fits").mkdir(exist_ok=True)
    (HERE / f"fits/{name}.json").write_text(json.dumps(values, indent=1, allow_nan=False))
