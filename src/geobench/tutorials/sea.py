"""The chemistry of carbon and the growth of plankton in sea water, as the knowledge
base states them (`carbonate_system_from_alkalinity`, `depth_integrated_production`),
with the constants and the light that they are given."""

from __future__ import annotations

import dataclasses

import numpy as np
from jaxtyping import Float


Samples = Float[np.ndarray, " sample"]


@dataclasses.dataclass(frozen=True)
class CarbonConstants:
    """What carbonate chemistry needs to know of water that is this warm and salty.

    Args:
        solubility: k₀ of carbon dioxide   [mol kg⁻¹ atm⁻¹].
        first: k₁ of carbonic acid, on the total scale   [mol kg⁻¹].
        second: k₂ of carbonic acid   [mol kg⁻¹].
        boric: k_B of boric acid   [mol kg⁻¹].
        water: k_w of water   [mol² kg⁻²].
        borate: All the boron dissolved   [mol kg⁻¹].
    """

    solubility: Samples
    first: Samples
    second: Samples
    boric: Samples
    water: Samples
    borate: Samples


def carbon_constants(temperature: Samples, salinity: Samples) -> CarbonConstants:
    """The constants of surface sea water, on the total scale of acidity.

    Args:
        temperature: T   [°C].
        salinity: S   [g kg⁻¹].

    References:
        Weiss (1974), doi:10.1016/0304-4203(74)90015-2, for k₀.
        Lueker et al. (2000), doi:10.1016/S0304-4203(00)00022-0, for k₁ and k₂.
        Dickson (1990), doi:10.1016/0198-0149(90)90004-F, for k_B.
        Millero (1995), doi:10.1016/0016-7037(94)00354-O, for k_w.
        Uppström (1974), doi:10.1016/0011-7471(74)90074-6, for the boron.
    """
    kelvin, salt = np.asarray(temperature) + 273.15, np.asarray(salinity)
    log, root, hundreds = np.log(kelvin), np.sqrt(salt), kelvin / 100
    solubility = np.exp(
        -60.2409
        + 93.4517 / hundreds
        + 23.3585 * np.log(hundreds)
        + salt * (0.023517 - 0.023656 * hundreds + 0.0047036 * hundreds**2)
    )
    first = 10 ** -(
        3633.86 / kelvin
        - 61.2172
        + 9.6777 * log
        - 0.011555 * salt
        + 0.0001152 * salt**2
    )
    second = 10 ** -(
        471.78 / kelvin + 25.929 - 3.16967 * log - 0.01781 * salt + 0.0001122 * salt**2
    )
    boric = np.exp(
        (-8966.9 - 2890.53 * root - 77.942 * salt + 1.728 * root**3 - 0.0996 * salt**2)
        / kelvin
        + 148.0248
        + 137.1942 * root
        + 1.62142 * salt
        - (24.4344 + 25.085 * root + 0.2474 * salt) * log
        + 0.053105 * root * kelvin
    )
    water = np.exp(
        148.9652
        - 13847.26 / kelvin
        - 23.6521 * log
        + root * (118.67 / kelvin - 5.977 + 1.0495 * log)
        - 0.01615 * salt
    )
    return CarbonConstants(
        solubility, first, second, boric, water, 4.157e-4 * salt / 35
    )


def carbonate_system(
    dissolved_carbon: Samples, alkalinity: Samples, constants: CarbonConstants
) -> tuple[Samples, Samples]:
    """The acidity of sea water, and the pressure of carbon dioxide it holds.

    Solves A = C k₁h/D + 2C k₁k₂/D + B k_B/(k_B + h) + k_w/h − h for h, with
    D = h² + k₁h + k₁k₂. Then p = C h² / (D k₀). The right side falls with h, so a
    bracket from pH 2 to pH 12 is halved fifty times in the logarithm.

    k₀ is the solubility of a real gas, so p is the fugacity, which is about 0.3 % below
    the partial pressure.

    Args:
        dissolved_carbon: C   [mol kg⁻¹].
        alkalinity: A   [mol kg⁻¹].
        constants: What the water's warmth and salt say.

    Returns:
        h [mol kg⁻¹] and p [atm], NaN where no acidity in the bracket balances.

    Examples:
        The knowledge base's own example, the sea off Bermuda:

        >>> water = carbon_constants(np.array([23.0]), np.array([36.6]))
        >>> found = carbonate_system(np.array([2050e-6]), np.array([2390e-6]), water)
        >>> [round(float(x[0]), 2) for x in (-np.log10(found[0]), 1e6 * found[1])]
        [8.11, 342.92]
    """
    k1, k2 = constants.first, constants.second

    def terms(acidity: Samples) -> Samples:
        return acidity**2 + k1 * acidity + k1 * k2

    def balance(acidity: Samples) -> Samples:
        # what the charges are out by
        carbonate = dissolved_carbon * k1 * (acidity + 2 * k2) / terms(acidity)
        borate = constants.borate * constants.boric / (constants.boric + acidity)
        return carbonate + borate + constants.water / acidity - acidity - alkalinity

    low = np.full_like(dissolved_carbon, 1e-12)
    high = np.full_like(dissolved_carbon, 1e-2)
    inside = balance(low) * balance(high) < 0
    for _ in range(50):
        middle = np.sqrt(low * high)
        above = balance(middle) > 0
        low, high = np.where(above, middle, low), np.where(above, high, middle)
    acidity = np.where(inside, np.sqrt(low * high), np.nan)
    pressure = dissolved_carbon * acidity**2 / (terms(acidity) * constants.solubility)
    return acidity, pressure


def growth_per_chlorophyll(temperature: Samples) -> Samples:
    """The carbon that a milligram of chlorophyll fixes in an hour, at its best depth.

    A polynomial in the temperature from −1 to 28.5 °C, and 1.13 and 4.0 outside
    (Behrenfeld & Falkowski 1997, doi:10.4319/lo.1997.42.1.0001)   [mg mg⁻¹ h⁻¹].

    Examples:
        >>> growth_per_chlorophyll(np.array([-2.0, 20.0, 30.0])).round(2).tolist()
        [1.13, 6.62, 4.0]
    """
    factors = [1.2956, 2.749e-1, 6.17e-2, -2.05e-2, 2.462e-3, -1.348e-4, 3.4132e-6]
    powers = np.polynomial.Polynomial([*factors, -3.27e-8])
    best = powers(np.clip(temperature, -1.0, 28.5))
    cold, warm = np.less(temperature, -1.0), np.greater(temperature, 28.5)
    return np.where(warm, 4.0, np.where(cold, 1.13, best))


def column_production(
    chlorophyll: Samples,
    best: Samples,
    light: Samples,
    lit_depth: Samples,
    daylength: Samples,
) -> Samples:
    """P = 0.66125 p E/(E + 4.1) Z C D: the carbon a column of sea fixes in a day.

    The vertically generalised production model.

    Args:
        chlorophyll: C, at the surface   [mg m⁻³].
        best: p, what `growth_per_chlorophyll` says   [mg mg⁻¹ h⁻¹].
        light: E, on the surface   [mol m⁻² d⁻¹].
        lit_depth: Z   [m].
        daylength: D   [h].

    Returns:
        P   [mg m⁻² d⁻¹].
    """
    return 0.66125 * best * light / (light + 4.1) * lit_depth * chlorophyll * daylength


def lit_depth(chlorophyll: Samples) -> Samples:
    """How deep a hundredth of the light reaches, from the chlorophyll at the surface.

    Morel & Berthon (1989), doi:10.4319/lo.1989.34.8.1545, as the production model of
    `column_production` is run for satellites   [m].

    Examples:
        >>> lit_depth(np.array([0.05, 5.0])).round(0).tolist()
        [97.0, 20.0]
    """
    chlorophyll = np.asarray(chlorophyll)
    poor = chlorophyll < 1
    column = np.where(poor, 38.0 * chlorophyll**0.425, 40.2 * chlorophyll**0.507)
    deep = 200.0 * column**-0.293
    return np.where(deep > 102, deep, 568.2 * column**-0.746)


def daylight(day: Samples, latitude: float) -> tuple[Samples, Samples]:
    """How long a day is, and how much sunlight comes in above the air.

    Args:
        day: The day of the year, from 1.
        latitude: φ   [°].

    Returns:
        The length [h] and the energy [MJ m⁻² d⁻¹].

    Examples:
        >>> length, energy = daylight(np.array([80.0, 172.0]), 31.67)
        >>> length.round(1).tolist(), energy.round(0).tolist()
        ([12.0, 14.1], [32.0, 41.0])
    """
    angle = 2 * np.pi * np.asarray(day) / 365
    phi, tilt = np.radians(latitude), 0.409 * np.sin(angle - 1.39)
    sunset = np.arccos(np.clip(-np.tan(phi) * np.tan(tilt), -1.0, 1.0))
    noon = np.cos(phi) * np.cos(tilt) * np.sin(sunset)
    mean = sunset * np.sin(phi) * np.sin(tilt) + noon
    # 0.0820 MJ m⁻² min⁻¹ over 1440 min, and the Earth nearer to the sun in January
    energy = 1440 / np.pi * 0.0820 * (1 + 0.033 * np.cos(angle)) * mean
    return 24 / np.pi * sunset, energy
