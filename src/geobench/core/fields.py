"""The maps of one variant of a run, saved so that they can be scored again without
running the method. Apart from ``record``, which the timed stages depend on."""

from __future__ import annotations

import dataclasses
from pathlib import Path

import numpy as np
import xarray as xr
from jaxtyping import Float, Int


@dataclasses.dataclass(frozen=True)
class ForecastMaps:
    """What a method and its rival forecast, and the maps that came true.

    Args:
        starts: The day each forecast starts from, as ``datetime.date.toordinal``
            counts them   [d].
        targets: The day each is for   [d].
        splits: Which held-out part each belongs to, from 1.
        latitudes: The rows, south to north   [° north].
        longitudes: The columns, west to east   [° east].
        prediction: The method's maps.
        rival: The rival's maps.
        reference: The true maps.
    """

    starts: Int[np.ndarray, " time"]
    targets: Int[np.ndarray, " time"]
    splits: Int[np.ndarray, " time"]
    latitudes: Float[np.ndarray, " y"]
    longitudes: Float[np.ndarray, " x"]
    prediction: Float[np.ndarray, "time y x"]
    rival: Float[np.ndarray, "time y x"]
    reference: Float[np.ndarray, "time y x"]


_MAPS = ("prediction", "rival", "reference")
_DAYS = ("starts", "targets", "splits")


def write_fields(path: str | Path, fields: ForecastMaps) -> None:
    """Write the maps as one NetCDF file, in single precision.

    Args:
        path: The file, under the folder the DVC stage declares as an output.
        fields: The maps.
    """
    maps = {
        name: (("time", "latitude", "longitude"), getattr(fields, name).astype("f4"))
        for name in _MAPS
    }
    coordinates = {name: ("time", getattr(fields, name)) for name in _DAYS}
    axes = {"latitude": fields.latitudes, "longitude": fields.longitudes}
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    encoding = {name: {"zlib": True, "complevel": 1} for name in _MAPS}
    xr.Dataset(maps, coordinates | axes).to_netcdf(path, encoding=encoding)


def read_fields(path: str | Path) -> ForecastMaps:
    """Read the maps that ``write_fields`` wrote, in double precision."""
    with xr.open_dataset(path) as saved:
        maps = {name: saved[name].to_numpy().astype(float) for name in _MAPS}
        days = {name: saved[name].to_numpy() for name in _DAYS}
        return ForecastMaps(
            latitudes=saved["latitude"].to_numpy(),
            longitudes=saved["longitude"].to_numpy(),
            **days,
            **maps,
        )
