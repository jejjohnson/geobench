"""The four units of tutorial 1.2, and the way from each to the next."""

import numpy as np
from chain import METHANE
from geophysix.columns import dry_air_column, mixing_ratio_from_column
from plumax.obs import ppm_m_to_column_mass

from geobench.tutorials.settings import read_settings


CONFIG = read_settings(__file__)
AIR_COLUMN = float(
    dry_air_column(CONFIG["atmosphere"])
)  # mol/m2 of air above sea level


def weight(pressure, temperature):
    """The mg/m2 of methane in one ppm m of air at a pressure (Pa) and a temperature (K)."""
    return 1e6 * np.asarray(
        ppm_m_to_column_mass(1.0, pressure_pa=pressure, temperature_k=temperature)
    )


def column_to_ppb(column):
    """A column of methane in kg/m2, as ppb of all the air above sea level."""
    return 1e9 * np.asarray(mixing_ratio_from_column(column / METHANE, AIR_COLUMN))


def density(celsius):
    """The kg in a cubic metre of pure methane at one atmosphere. A cubic metre of gas is
    a million ppm over one metre."""
    return float(weight(CONFIG["atmosphere"], celsius + CONFIG["kelvin"])) * 1e-6 * 1e6
