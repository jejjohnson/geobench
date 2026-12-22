"""What an Argo float read on its way up: temperature and salinity against pressure, one
profile every few days, from the file its data centre keeps of them all."""

from __future__ import annotations

import dataclasses
from collections.abc import Iterable
from pathlib import Path

import numpy as np
from jaxtyping import Bool, Float
from scipy import io


@dataclasses.dataclass(frozen=True)
class Profile:
    """The good readings of one profile, from the surface down.

    Args:
        pressure: Where each reading was taken, increasing   [dbar].
        temperature: The temperature of each   [°C].
        salinity: The practical salinity of each, NaN where it is not good.
    """

    pressure: Float[np.ndarray, " level"]
    temperature: Float[np.ndarray, " level"]
    salinity: Float[np.ndarray, " level"]

    def is_full(self, readings: int, widest_gap: float) -> bool:
        """Whether it has this many readings, and no gap wider than this   [dbar].

        Examples:
            >>> levels = np.array([2.0, 4.0, 10.0])
            >>> profile = Profile(levels, levels, levels)
            >>> profile.is_full(3, 6.0), profile.is_full(3, 5.0)
            (True, False)
        """
        if self.pressure.size < readings:
            return False
        return bool(np.max(np.diff(self.pressure)) <= widest_gap)

    def with_salinity(self) -> Profile:
        """The readings whose salinity is good too."""
        good = np.isfinite(self.salinity)
        columns = (self.pressure, self.temperature, self.salinity)
        return Profile(*(values[good] for values in columns))


def read_float(path: str | Path, flags: Iterable[int]) -> list[Profile]:
    """The profiles of one float, in the order it made them.

    The values are the adjusted ones, which the data centre has checked and corrected.

    Args:
        path: The float's ``_prof.nc`` file, in the classic netCDF format.
        flags: The quality flags a reading may carry (1 is good, 2 probably good).

    Returns:
        One profile for each in the file, with the readings whose pressure and
        temperature are good; it may have none.
    """
    kept = [str(flag).encode() for flag in flags]

    with io.netcdf_file(str(path), mmap=False) as file:

        def good(name: str) -> tuple[np.ndarray, Bool[np.ndarray, "profile level"]]:
            values = np.array(file.variables[f"{name}_ADJUSTED"][:], dtype=float)
            marks = np.array(file.variables[f"{name}_ADJUSTED_QC"][:])
            return values, np.isin(marks, kept)

        pressure, pressure_good = good("PRES")
        temperature, temperature_good = good("TEMP")
        salinity, salinity_good = good("PSAL")

    salinity = np.where(salinity_good, salinity, np.nan)
    profiles = []
    for row, usable in enumerate(pressure_good & temperature_good):
        order = np.argsort(pressure[row, usable])
        columns = (pressure, temperature, salinity)
        profiles.append(Profile(*(values[row, usable][order] for values in columns)))
    return profiles
