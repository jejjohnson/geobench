"""The maps, the filled record or the estimated readings of one variant of a run, saved
so that they can be scored again without running the method. Apart from ``record``,
which the timed stages depend on."""

from __future__ import annotations

import dataclasses
from pathlib import Path
from typing import Any

import numpy as np
import xarray as xr
from jaxtyping import Bool, Float, Int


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


@dataclasses.dataclass(frozen=True)
class FilledMaps:
    """Maps with holes, what a method and its rival put in them, and what was there.

    Args:
        days: The day of each map, as ``datetime.date.toordinal`` counts them   [d].
        splits: Which part each belongs to, from 1. Each part was filled on its own.
        latitudes: The rows, south to north   [° north].
        longitudes: The columns, west to east   [° east].
        prediction: The method's maps, which keep the cells it was given.
        rival: The rival's maps, not finite in a cell that was never seen.
        reference: The true maps, not finite where nothing was measured.
        seen: The cells that the method was given.
        judged: The hidden cells that count for the score.
    """

    days: Int[np.ndarray, " time"]
    splits: Int[np.ndarray, " time"]
    latitudes: Float[np.ndarray, " y"]
    longitudes: Float[np.ndarray, " x"]
    prediction: Float[np.ndarray, "time y x"]
    rival: Float[np.ndarray, "time y x"]
    reference: Float[np.ndarray, "time y x"]
    seen: Bool[np.ndarray, "time y x"]
    judged: Bool[np.ndarray, "time y x"]


@dataclasses.dataclass(frozen=True)
class FilledSeries:
    """A record with days hidden, what a method and its rival put there, and the truth.

    Args:
        days: Every day in order, as ``datetime.date.toordinal`` counts them   [d].
        prediction: The method's value on every day.
        spread: The standard deviation that the method states for a reading.
        rival: The rival's value on every day, which states none.
        reference: The readings, NaN on a day without one.
        seen: The days whose reading the method was given.
        judged: The days whose reading was hidden, which count for the score.
        draws: Whole records that the method holds possible, as they would be read.
    """

    days: Int[np.ndarray, " time"]
    prediction: Float[np.ndarray, " time"]
    spread: Float[np.ndarray, " time"]
    rival: Float[np.ndarray, " time"]
    reference: Float[np.ndarray, " time"]
    seen: Bool[np.ndarray, " time"]
    judged: Bool[np.ndarray, " time"]
    draws: Float[np.ndarray, "draw time"]


@dataclasses.dataclass(frozen=True)
class EstimatedReadings:
    """What a method and its rival gave for one quantity of a profile, from the others.

    One row for each reading that was asked about, in each split and each draw of the
    readings learnt from.

    Args:
        splits: Which held-out part the reading belongs to, from 1.
        draws: Which draw of the readings learnt from, from 1.
        profiles: The number of its profile, from 0, in the order they were made.
        days: The day of its profile, as ``datetime.date.toordinal`` counts them   [d].
        pressure: Where it was taken   [dbar].
        temperature: The temperature there, which both were given   [°C].
        reference: The quantity itself, which was hidden.
        prediction: The method's value.
        spread: The standard deviation that the method states for a reading.
        rival: The rival's value.
        rival_spread: The one that the rival states.
    """

    splits: Int[np.ndarray, " row"]
    draws: Int[np.ndarray, " row"]
    profiles: Int[np.ndarray, " row"]
    days: Int[np.ndarray, " row"]
    pressure: Float[np.ndarray, " row"]
    temperature: Float[np.ndarray, " row"]
    reference: Float[np.ndarray, " row"]
    prediction: Float[np.ndarray, " row"]
    spread: Float[np.ndarray, " row"]
    rival: Float[np.ndarray, " row"]
    rival_spread: Float[np.ndarray, " row"]


@dataclasses.dataclass(frozen=True)
class MappedSections:
    """Sections that a filter mapped from a few visits a cycle, and what was there.

    Args:
        days: The day of each cycle, as ``datetime.date.toordinal`` counts them   [d].
        splits: Which held-out part each belongs to, from 1.
        longitudes: Where each section lies   [° east].
        latitudes: The middle of each box, south to north   [° north].
        prediction: The method's map after the visits of a cycle.
        spread: The standard deviation that the method states for it.
        visited: The boxes that the method read in that cycle.
        rival: The rival's map.
        rival_spread: The standard deviation that the rival states.
        rival_visited: The boxes that the rival read.
        reference: The true height, the same in every try.
    """

    days: Int[np.ndarray, " time"]
    splits: Int[np.ndarray, " time"]
    longitudes: Float[np.ndarray, " section"]
    latitudes: Float[np.ndarray, " box"]
    prediction: Float[np.ndarray, "try section time box"]
    spread: Float[np.ndarray, "try section time box"]
    visited: Bool[np.ndarray, "try section time box"]
    rival: Float[np.ndarray, "try section time box"]
    rival_spread: Float[np.ndarray, "try section time box"]
    rival_visited: Bool[np.ndarray, "try section time box"]
    reference: Float[np.ndarray, "section time box"]


@dataclasses.dataclass(frozen=True)
class AlarmedSeries:
    """A record read as it came in, when a method and its rival raised an alarm, and
    the rises they were to catch.

    Args:
        seconds: When each reading was taken, since 1970 in UTC   [s].
        splits: Which held-out part each belongs to, from 1.
        levels: The reading.
        usual: The usual level the method compared it with, NaN where it had none.
        rising: The readings between the start and the crest of a rise that counts.
        judged: The readings at which an alarm outside a rise is a false one.
        alarms: Where the method raised one.
        rival_alarms: Where the rival did.
    """

    seconds: Int[np.ndarray, " time"]
    splits: Int[np.ndarray, " time"]
    levels: Float[np.ndarray, " time"]
    usual: Float[np.ndarray, " time"]
    rising: Bool[np.ndarray, " time"]
    judged: Bool[np.ndarray, " time"]
    alarms: Bool[np.ndarray, " time"]
    rival_alarms: Bool[np.ndarray, " time"]


_MAPS = ("prediction", "rival", "reference")
_DAYS = ("starts", "targets", "splits")
_MASKS = ("seen", "judged")


def _write(
    path: str | Path,
    fields: ForecastMaps | FilledMaps,
    days: tuple[str, ...],
    masks: tuple[str, ...] = (),
) -> None:
    axes = ("time", "latitude", "longitude")
    maps: dict[str, Any] = {
        name: (axes, getattr(fields, name).astype("f4")) for name in _MAPS
    }
    maps |= {name: (axes, getattr(fields, name).astype("i1")) for name in masks}
    coordinates: dict[str, Any] = {
        name: ("time", getattr(fields, name)) for name in days
    }
    coordinates |= {"latitude": fields.latitudes, "longitude": fields.longitudes}
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    encoding = {name: {"zlib": True, "complevel": 1} for name in maps}
    xr.Dataset(maps, coordinates).to_netcdf(path, encoding=encoding)


def write_fields(path: str | Path, fields: ForecastMaps) -> None:
    """Write the maps as one NetCDF file, in single precision.

    Args:
        path: The file, under the folder the DVC stage declares as an output.
        fields: The maps.
    """
    _write(path, fields, _DAYS)


def write_filled(path: str | Path, fields: FilledMaps) -> None:
    """Write filled maps as ``write_fields`` writes forecasts, the masks as 0 and 1."""
    _write(path, fields, ("days", "splits"), _MASKS)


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


def read_filled(path: str | Path) -> FilledMaps:
    """Read the maps that ``write_filled`` wrote, in double precision."""
    with xr.open_dataset(path) as saved:
        return FilledMaps(
            days=saved["days"].to_numpy(),
            splits=saved["splits"].to_numpy(),
            latitudes=saved["latitude"].to_numpy(),
            longitudes=saved["longitude"].to_numpy(),
            **{name: saved[name].to_numpy().astype(float) for name in _MAPS},
            **{name: saved[name].to_numpy().astype(bool) for name in _MASKS},
        )


def write_columns(
    path: str | Path, table: FilledSeries | EstimatedReadings | AlarmedSeries
) -> None:
    """Write arrays of one length, and draws of them, as one NetCDF file.

    They are kept in double precision.
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    arrays = {f.name: getattr(table, f.name) for f in dataclasses.fields(table)}
    columns = {
        name: (("draw", "row")[-values.ndim :], values)
        for name, values in arrays.items()
    }
    encoding = {name: {"zlib": True, "complevel": 1} for name in columns}
    xr.Dataset(columns).to_netcdf(path, encoding=encoding)


def read_columns[Table: (FilledSeries, EstimatedReadings, AlarmedSeries)](
    path: str | Path, kind: type[Table]
) -> Table:
    """Read the arrays that ``write_columns`` wrote, as the class they came from."""
    with xr.open_dataset(path) as saved:
        columns = {
            field.name: saved[field.name].to_numpy()
            for field in dataclasses.fields(kind)
        }
    return kind(**columns)


_ALONG = {
    "days": ("time",),
    "splits": ("time",),
    "longitudes": ("section",),
    "latitudes": ("box",),
    "reference": ("section", "time", "box"),
}
_VISITED = ("visited", "rival_visited")


def write_sections(path: str | Path, mapped: MappedSections) -> None:
    """Write mapped sections as one NetCDF file, in double precision, the visits as 0
    and 1."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    arrays = {f.name: getattr(mapped, f.name) for f in dataclasses.fields(mapped)}
    arrays |= {name: arrays[name].astype("i1") for name in _VISITED}
    each = ("try", "section", "time", "box")
    columns = {name: (_ALONG.get(name, each), v) for name, v in arrays.items()}
    encoding = {name: {"zlib": True, "complevel": 1} for name in columns}
    xr.Dataset(columns).to_netcdf(path, encoding=encoding)


def read_sections(path: str | Path) -> MappedSections:
    """Read the sections that ``write_sections`` wrote."""
    with xr.open_dataset(path) as saved:
        arrays = {
            field.name: saved[field.name].to_numpy()
            for field in dataclasses.fields(MappedSections)
        }
    return MappedSections(
        **arrays | {name: arrays[name].astype(bool) for name in _VISITED}
    )
