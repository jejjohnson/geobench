"""Sea level maps of a wide ocean, made patch by patch and joined.

geopatcher cuts the grid into boxes of one size in km, which cross the date line, and
joins their maps with weights that fall across the strip that neighbours share. This
module says what each patch is mapped with: its class of ocean, the grid and the passes
of its methods, and where quasi-geostrophic flow gives way to an optimal interpolation.
"""

from __future__ import annotations

import dataclasses
from collections.abc import Callable, Iterable, Mapping, Sequence
from typing import TYPE_CHECKING, Any

import numpy as np
import xarray as xr
from jaxtyping import Bool, Float

from geobench.kb.backends.geostack.altimeter_maps import centers


if TYPE_CHECKING:
    from geopatcher import SpatialPatcher
    from geopatcher.spatial.geometry import GeodesicIndices

#: The dims of the maps.
DIMS = ("time", "lat", "lon")


def _km_per_degree() -> float:
    from geophysix.earth import SPHERE, meridian_degree_length

    return float(meridian_degree_length(0.0, earth=SPHERE)) / 1e3


# --- fields on a grid ---------------------------------------------------------


def facing(field: xr.DataArray, lon: Sequence[float]) -> xr.DataArray:
    """A field with its longitudes counted as those of a range.

    Files count from 0° or from −180°, and a patch over the date line goes on past
    180°. A field that lies within 180° of the middle of the range comes back as it is.

    Args:
        field: A field on increasing `lon` [degrees].
        lon: The range, whose first two numbers are its ends.

    Returns:
        The field, on increasing longitudes within 180° of the middle of the range.

    Examples:
        >>> field = xr.DataArray([1, 2, 3], {"lon": [-170.0, 0.0, 170.0]}, ("lon",))
        >>> facing(field, [170.0, 200.0])["lon"].values.tolist()
        [170.0, 190.0, 360.0]
    """
    middle = 0.5 * (lon[0] + lon[1])
    here = field["lon"].values
    if np.all(np.abs(here - middle) <= 180.0):
        return field
    moved = middle + (here - middle + 180.0) % 360.0 - 180.0
    return field.assign_coords(lon=moved).sortby("lon").drop_duplicates("lon")


def on_cells(
    field: xr.DataArray, lat: Float[np.ndarray, " y"], lon: Float[np.ndarray, " x"]
) -> xr.DataArray:
    """A field on the cells of a grid, each with the value of its nearest place.

    Args:
        field: A field on increasing `lat` and `lon`, however it counts longitudes. It
            holds outside its edges too.
        lat: The latitudes of the grid.
        lon: The longitudes of the grid.
    """
    near = facing(field, [lon[0], lon[-1]]).sel(lat=lat, lon=lon, method="nearest")
    return near.assign_coords(lat=lat, lon=lon).transpose(..., "lat", "lon")


def distance_from(places: xr.DataArray) -> xr.DataArray:
    """The distance of every cell from the nearest one that is True [km].

    Only the cells of the grid are seen. Without a True one the distance is infinite.

    Args:
        places: True or False on evenly spaced `lat` and `lon`.
    """
    from xrops.mask import distance_to_coast

    return distance_to_coast(~places.astype(bool))


def ramp(
    distance: xr.DataArray | Float[np.ndarray, "*n"], over: float
) -> xr.DataArray | Float[np.ndarray, "*n"]:
    """min(1, max(0, d / D)): zero up to d = 0, and one from D on.

    Args:
        distance: d.
        over: D, in the unit of d.

    Examples:
        >>> ramp(np.array([-10.0, 50.0, 300.0]), 100.0).tolist()
        [0.0, 0.5, 1.0]
    """
    return (distance / over).clip(0.0, 1.0)


# --- the patches --------------------------------------------------------------


def shared_strip(
    *,
    overlap_km: float,
    overlap_radii: float | None = None,
    wave_speed: float | None = None,
    overlap_most_km: float | None = None,
) -> float | Callable[[float, float], float]:
    """The width of the strip that two patches share [km].

        width(φ) = min(most, max(overlap, n c / |f(φ)|))

    An error at the edge of a patch fades over about one deformation radius c/|f|, which
    grows towards the equator.

    Args:
        overlap_km: The least width.
        overlap_radii: n, how many deformation radii the strip holds. `None` gives every
            patch the least width.
        wave_speed: c, the speed of the first baroclinic long gravity wave [m/s].
        overlap_most_km: The largest width, less than a patch.

    Returns:
        A number, or a function of the latitude and the longitude [degrees].

    Raises:
        ValueError: If deformation radii are asked for without c or the largest width.
    """
    if overlap_radii is None:
        return overlap_km
    if wave_speed is None or overlap_most_km is None:
        raise ValueError("overlap_radii needs a wave_speed and an overlap_most_km")
    from geophysix.rotation import coriolis

    def width(lat: float, lon: float) -> float:
        rate = abs(float(coriolis(lat)))
        radii = np.inf if rate == 0.0 else overlap_radii * wave_speed / rate / 1e3
        return float(min(overlap_most_km, max(overlap_km, radii)))

    return width


@dataclasses.dataclass(frozen=True)
class PatchedGrid:
    """A grid of longitudes and latitudes, cut into boxes of one size.

    Attributes:
        lat: The latitudes of the cells.
        lon: Their longitudes.
        patcher: geopatcher's cut and join.
    """

    lat: Float[np.ndarray, " y"]
    lon: Float[np.ndarray, " x"]
    patcher: SpatialPatcher

    def _domain(self, **more: np.ndarray) -> Any:
        from geopatcher.fields import GridDomain

        return GridDomain({**more, "lat": self.lat, "lon": self.lon})

    def boxes(self) -> dict[str, GeodesicIndices]:
        """The cells of each patch, by a name made of its middle, as `38.00N_65.50W`.

        A box without sea is left out.
        """
        domain, geometry = self._domain(), self.patcher.geometry
        return {
            _name(*anchor): geometry.neighborhood(domain, anchor)
            for anchor in self.patcher.sampler.anchors(domain, geometry)
        }

    def join(
        self,
        maps: Iterable[tuple[GeodesicIndices, Float[np.ndarray, "time y x"]]],
        days: int,
    ) -> Float[np.ndarray, "time lat lon"]:
        """x̂ = Σᵣ wᵣ x̂ᵣ / Σᵣ wᵣ, one patch in memory at a time.

        Args:
            maps: The cells of each patch, from `boxes`, and its maps.
            days: How many maps a patch has.

        Returns:
            The maps on the whole grid, NaN where no patch has a value.
        """
        return self._merge(self.patcher.aggregation, maps, days)

    def variance(
        self,
        maps: Iterable[tuple[GeodesicIndices, Float[np.ndarray, "time y x"]]],
        days: int,
    ) -> Float[np.ndarray, "time lat lon"]:
        """How much the patches of a cell differ, as `seam_scores` of xrops needs it.

        Args:
            maps: As for `join`.
            days: As for `join`.

        Returns:
            The variance over the patches of a cell, NaN where only one has a value.
        """
        from geopatcher.spatial import aggregation

        return self._merge(aggregation.Variance(), maps, days)

    def _merge(self, aggregation: Any, maps: Iterable[tuple], days: int) -> np.ndarray:
        from geopatcher import Patch

        domain = self._domain(time=np.arange(days))

        def patches() -> Iterable[Patch]:
            for cells, data in maps:
                box = self.patcher.geometry.neighborhood(domain, cells.centre)
                weights = self.patcher.window.patch_weights(box)
                yield Patch(
                    data=data, anchor=cells.centre, indices=box, weights=weights
                )

        return np.asarray(aggregation.merge(patches(), domain))

    def shares(self, classes: Mapping[str, str]) -> xr.DataArray:
        """How much of each cell the patches of each class make.

        Args:
            classes: The class of each patch, by the name in `boxes`.

        Returns:
            The share over `(class, lat, lon)`, 0 where no patch is. It adds up to one
            elsewhere, and goes from class to class as smoothly as the maps.
        """
        boxes, names = self.boxes(), sorted(set(classes.values()))
        parts = [
            self.join(
                (
                    (cells, np.full((1, *cells.shape), float(classes[name] == each)))
                    for name, cells in boxes.items()
                ),
                days=1,
            )[0]
            for each in names
        ]
        return xr.DataArray(
            np.nan_to_num(np.stack(parts)),
            {"class": names, "lat": self.lat, "lon": self.lon},
            ("class", "lat", "lon"),
        )


def _name(lat: float, lon: float) -> str:
    north, east = "NS"[lat < 0], "EW"[lon < 0]
    return f"{abs(lat):05.2f}{north}_{abs(lon):06.2f}{east}"


def patched_grid(
    lon: Sequence[float],
    lat: Sequence[float],
    *,
    size_km: float,
    sea: Bool[np.ndarray, "y x"] | None = None,
    **strip: float,
) -> PatchedGrid:
    """Cut a grid into patches.

    Args:
        lon: The first and the last longitude of the grid, and its step [degrees]. One
            that goes round the Earth ends a step before it is back at its first.
        lat: The same for the latitude.
        size_km: The height and the width of a patch.
        sea: Where the grid has sea. A patch without any is left out. `None` keeps all.
        strip: The settings of `shared_strip`.

    Returns:
        The grid and its patches.

    Raises:
        ValueError: If the grid holds a meridian twice.
    """
    from geopatcher import SpatialPatcher, spatial

    if lon[1] - lon[0] > 360.0 - 0.5 * lon[2]:
        raise ValueError(
            f"a grid from {lon[0]}° to {lon[1]}° holds a meridian twice: end it a step "
            "earlier"
        )
    width = shared_strip(**strip)
    patcher = SpatialPatcher(
        geometry=spatial.geometry.GeodesicBox(size_km=size_km),
        sampler=spatial.sampler.GeodesicStride(overlap_km=width, sea=sea),
        window=spatial.window.LinearEdge(width_km=width),
        aggregation=spatial.aggregation.OverlapAdd(),
    )
    return PatchedGrid(centers(lat), centers(lon), patcher)


# --- the class of a patch -----------------------------------------------------


def patch_classes(
    boxes: Mapping[str, GeodesicIndices],
    classes: Mapping[str, Mapping[str, Any]],
    *,
    sea: Bool[np.ndarray, "y x"] | None = None,
    variance: Float[np.ndarray, "y x"] | None = None,
    to_land: Float[np.ndarray, "y x"] | None = None,
) -> dict[str, str]:
    """The class of each patch: the first whose rules all hold.

    | Rule | Holds when |
    |---|---|
    | `lat: [south, north]` | the middle of the patch lies between the two [degrees] |
    | `poleward_of: 60` | the middle is this far from the equator or more [degrees] |
    | `variance_above: 0.02` | the mean variance of its sea level reaches this [m²] |
    | `coast_km: 200` | half of its sea or more is this near to land [km] |

    A class without a rule takes every patch that is left, so it comes last.

    Args:
        boxes: The cells of each patch, from `PatchedGrid.boxes`.
        classes: The rules of each class, beside the `run` it is mapped with.
        sea: Where the grid has sea. `None` is sea everywhere.
        variance: The variance of the sea level anomaly over time on the grid [m²], from
            another product than the maps.
        to_land: The distance to land on the grid [km], from `distance_from`.

    Raises:
        ValueError: If a class has an unknown rule, a rule has no field to go by, or no
            class takes a patch.
    """
    known = {"run", "lat", "poleward_of", "variance_above", "coast_km"}
    for name, rules in classes.items():
        if unknown := set(rules) - known:
            raise ValueError(
                f"the class {name} has no rule {', '.join(sorted(unknown))}"
            )
        if "variance_above" in rules and variance is None:
            raise ValueError(f"the class {name} needs a map of the variance")
        if "coast_km" in rules and to_land is None:
            raise ValueError(f"the class {name} needs a map of the land")

    def holds(name: str, rules: Mapping[str, Any]) -> bool:
        cells = boxes[name]
        at_sea = np.ones(cells.shape, bool) if sea is None else _of_patch(sea, cells)
        lat = cells.centre[0]
        checks = []
        if "lat" in rules:
            checks.append(rules["lat"][0] <= lat <= rules["lat"][1])
        if "poleward_of" in rules:
            checks.append(abs(lat) >= rules["poleward_of"])
        if "variance_above" in rules:
            seen = _of_patch(variance, cells)[at_sea]
            seen = seen[np.isfinite(seen)]
            checks.append(seen.size > 0 and seen.mean() >= rules["variance_above"])
        if "coast_km" in rules:
            near = _of_patch(to_land, cells)[at_sea] <= rules["coast_km"]
            checks.append(near.size > 0 and near.mean() >= 0.5)
        return all(checks)

    found = {}
    for name in boxes:
        fitting = (each for each, rules in classes.items() if holds(name, rules))
        found[name] = next(fitting, None)
        if found[name] is None:
            raise ValueError(f"no class takes the patch {name}: give the last no rule")
    return found


def _of_patch(
    field: Float[np.ndarray, "y x"], cells: GeodesicIndices
) -> Float[np.ndarray, "north east"]:
    return np.asarray(field)[cells["lat"]][:, cells["lon"]]


# --- what a patch is mapped on ------------------------------------------------


@dataclasses.dataclass(frozen=True)
class Frame:
    """The cells that a method maps in a patch, and the box of what it reads.

    Attributes:
        lon: The first and the last longitude of the cells, and their step [degrees].
            They grow through a patch over the date line.
        lat: The same for the latitude.
        box: The bounds of `lon` and `lat` of the passes, and of the maps that hold the
            edges of quasi-geostrophic flow.
        rows: The rows of the patch that these are.
    """

    lon: list[float]
    lat: list[float]
    box: dict[str, list[float]]
    rows: slice

    def cut(self, wide: Mapping[str, Any]) -> dict[str, Any]:
        """The `wide` grid of a run, cut to the box, with its cells where they were.

        Raises:
            ValueError: If what is left does not hold the cells of the frame.
        """
        axes = {name: _cut_axis(wide[name], *self.box[name]) for name in ("lon", "lat")}
        for name, inner in (("lon", self.lon), ("lat", self.lat)):
            first, last, _ = axes[name]
            if inner[0] < first - 1e-6 or inner[1] > last + 1e-6:
                raise ValueError(
                    f"the wide grid holds {name} {first}° to {last}° of a patch from "
                    f"{inner[0]}° to {inner[1]}°: give it a finer step or more margin"
                )
        return {**wide, **axes}


def _cut_axis(axis: Sequence[float], low: float, high: float) -> list[float]:
    """The part of an axis [first, last, step] between two places, on the same cells."""
    first, last, step = axis
    count = round((last - first) / step)
    # a small share of a step for the round-off
    start = int(np.ceil((low - first) / step - 1e-6))
    stop = int(np.floor((high - first) / step + 1e-6))
    if last - first < 360.0 - 1.5 * step:
        start, stop = max(start, 0), min(stop, count)
    if stop < start:
        raise ValueError(f"the grid from {first}° to {last}° misses {low}° to {high}°")
    ends = [last if k == count else first + k * step for k in (start, stop)]
    return [*ends, step]


def patch_frame(
    grid: PatchedGrid,
    cells: GeodesicIndices,
    box: Mapping[str, Sequence[float]],
    margin_km: float,
) -> Frame:
    """The cells of a patch, and its box with a margin.

    Args:
        grid: The whole grid.
        cells: Those of the patch.
        box: The bounds of `lon` and `lat` of the whole experiment, which hold but for
            the longitudes of a box that goes round the Earth.
        margin_km: How far the box reaches beyond the patch.
    """
    lat, lon = grid.lat[cells["lat"]], grid.lon[cells["lon"]]
    if not isinstance(cells["lon"], slice):
        lon = np.unwrap(lon, period=360.0)
    north = margin_km / _km_per_degree()
    east = north / np.cos(np.radians(cells.centre[0]))
    south_north = np.array([lat[0] - north, lat[-1] + north])
    south_north = np.clip(south_north, box["lat"][0], box["lat"][1])
    west_east = np.array([lon[0] - east, lon[-1] + east])
    if box["lon"][1] - box["lon"][0] < 360.0:
        west_east = np.clip(west_east, box["lon"][0], box["lon"][1])
    elif west_east[1] - west_east[0] > 360.0:
        west_east = np.array(box["lon"], float)
    steps = [float(axis[1] - axis[0]) for axis in (grid.lon, grid.lat)]
    return Frame(
        lon=[float(lon[0]), float(lon[-1]), steps[0]],
        lat=[float(lat[0]), float(lat[-1]), steps[1]],
        box={"lon": west_east.tolist(), "lat": south_north.tolist()},
        rows=slice(0, lat.size),
    )


# --- where QG gives way -------------------------------------------------------


@dataclasses.dataclass(frozen=True)
class Fade:
    """Where the maps of quasi-geostrophic flow fade out into those of another method.

        w(φ) = min(1, max(0, (|φ| − φ₀) / (φ₁ − φ₀)))

    Towards the poles it falls in the same way, and near shallow water over a distance.
    The smallest of them holds.

    Attributes:
        equator: φ₀ and φ₁, where QG begins and where it holds alone [degrees].
        poleward: Where QG begins to fade and where it ends [degrees], or `None`.
        near_shallow: The weight near shallow water, on the whole grid, or `None`.
    """

    equator: tuple[float, float]
    poleward: tuple[float, float] | None = None
    near_shallow: Float[np.ndarray, "y x"] | None = None

    def __post_init__(self) -> None:
        for limits in (self.equator, self.poleward):
            if limits is not None and not 0.0 <= limits[0] < limits[1] <= 90.0:
                raise ValueError(f"a fade goes from one latitude to a higher: {limits}")
        if self.poleward is not None and self.poleward[0] < self.equator[1]:
            raise ValueError("QG fades towards the pole before it holds")

    @property
    def last(self) -> float:
        """The latitude at which QG ends."""
        return 90.0 if self.poleward is None else self.poleward[1]

    def by_latitude(self, lat: Float[np.ndarray, " y"]) -> Float[np.ndarray, " y"]:
        """w at some latitudes, on both sides of the equator."""
        away = np.abs(lat)
        begins, holds = self.equator
        weight = ramp(away - begins, holds - begins)
        if self.poleward is not None:
            weakens, ends = self.poleward
            weight = np.minimum(weight, ramp(ends - away, ends - weakens))
        return weight

    def of_patch(
        self, grid: PatchedGrid, cells: GeodesicIndices
    ) -> Float[np.ndarray, "north east"]:
        """w on the cells of a patch."""
        rows = self.by_latitude(grid.lat[cells["lat"]])
        weight = np.repeat(rows[:, None], cells.shape[1], axis=1)
        if self.near_shallow is not None:
            weight = np.minimum(weight, _of_patch(self.near_shallow, cells))
        return weight


def qg_frames(
    frame: Frame,
    weight: Float[np.ndarray, "north east"],
    fade: Fade,
    box: Mapping[str, Sequence[float]],
    size_km: float,
) -> list[Frame]:
    """The parts of a patch where quasi-geostrophic flow counts, none if it does not.

    A patch that crosses the latitude where QG begins ends there for QG, whose edge then
    holds the maps that it starts from. Its box is kept as tall as a patch, away from
    the equator, so that a thin part of a patch is no thin box for the flow.

    Args:
        frame: The whole patch.
        weight: w on its cells, from `Fade.of_patch`.
        fade: The latitudes between which QG runs.
        box: The bounds of `lat` of the whole experiment.
        size_km: The height of a patch.

    Returns:
        One frame for each side of the equator that the patch reaches with a weight.
    """
    lat = np.linspace(frame.lat[0], frame.lat[1], len(weight))
    counts = np.any(weight > 0.0, axis=1)
    tall = size_km / _km_per_degree()
    frames = []
    for side in (1.0, -1.0):
        rows = np.flatnonzero(counts & (side * lat > 0.0))
        if not rows.size:
            continue
        # --- |φ| of the box, within what QG may use ---
        limits = np.sort(side * np.array(box["lat"], float))
        least, most = np.clip(limits, fade.equator[0], fade.last)
        near, far = np.clip(np.sort(side * np.array(frame.box["lat"])), least, most)
        far = min(most, max(far, near + tall))
        near = max(least, min(near, far - tall))
        first, last = rows[0], rows[-1]
        frames.append(
            Frame(
                lon=frame.lon,
                lat=[float(lat[first]), float(lat[last]), frame.lat[2]],
                box={
                    "lon": frame.box["lon"],
                    "lat": sorted([float(side * near), float(side * far)]),
                },
                rows=slice(int(first), int(last) + 1),
            )
        )
    return frames


def faded(
    flow: Float[np.ndarray, "*time y x"],
    into: Float[np.ndarray, "*time y x"],
    weight: Float[np.ndarray, "y x"],
) -> Float[np.ndarray, "*time y x"]:
    """x̂ = w x̂_QG + (1 − w) x̂_OI.

    Args:
        flow: x̂_QG. Where w is zero it does not count, whatever it is.
        into: x̂_OI.
        weight: w.
    """
    counted = np.where(weight > 0.0, flow, into)
    # so written, two equal maps give the same map back to the last digit
    return into + weight * (counted - into)


def false_current(
    flow: Float[np.ndarray, "*time y x"],
    into: Float[np.ndarray, "*time y x"],
    weight: Float[np.ndarray, "y x"],
    lat: Float[np.ndarray, " y"],
    lon: Float[np.ndarray, " x"],
) -> Float[np.ndarray, "*time y x"]:
    """The speed of the current that a fade between two maps makes [m/s].

        |u| = (g / |f|) |x̂_QG − x̂_OI| |∇w|

    The slope of the weight is not one of the sea, and it makes the larger a current the
    more the two maps differ. A wider fade makes a smaller one.

    Args:
        flow: x̂_QG [m].
        into: x̂_OI [m].
        weight: w.
        lat: The latitudes of the cells.
        lon: Their longitudes.

    Returns:
        The speed, zero where one map holds alone.
    """
    from geophysix.constants import STANDARD
    from geophysix.rotation import coriolis

    degree = 1e3 * _km_per_degree()
    # ∂w/∂y and ∂w/∂x, the second in the metres of each row
    slopes = [np.zeros(weight.shape)] * 2
    if lat.size > 1:
        slopes[0] = np.gradient(weight, lat * degree, axis=0)
    if lon.size > 1:
        along = np.gradient(weight, lon * degree, axis=1)
        slopes[1] = along / np.cos(np.radians(lat))[:, None]
    steepness = np.hypot(*slopes)
    differs = np.where(weight > 0.0, np.abs(flow - into), 0.0)
    rate = np.abs(np.asarray(coriolis(lat)))[:, None]
    # f is zero on the equator, where w is flat
    per_slope = np.divide(
        STANDARD.standard_gravity * steepness,
        rate,
        out=np.zeros(weight.shape),
        where=steepness > 0.0,
    )
    return per_slope * differs


def map_patch(
    frame: Frame,
    maps_of: Callable[[Frame, bool], Float[np.ndarray, "time y x"]],
    *,
    fade: tuple[Float[np.ndarray, "north east"], list[Frame]] | None = None,
) -> tuple[Float[np.ndarray, "time north east"], dict[str, float]]:
    """The maps of a patch, by its method alone or faded into another.

    Args:
        frame: The patch.
        maps_of: From a frame to its maps, by the method of the patch if the second
            argument is true, and by the one that it fades into otherwise.
        fade: w on the patch and the parts where the method counts, from `qg_frames`.
            `None` maps the whole patch with the method.

    Returns:
        The maps, and what the fade did: the root mean square and the largest of
        `false_current` [m/s] over the cells where both methods count. It is empty where
        only one does. The method does not run in a patch where w is zero.
    """
    if fade is None or np.all(fade[0] == 1.0):
        return maps_of(frame, True), {}
    weight, parts = fade
    into = maps_of(frame, False)
    if not parts:
        return into, {}
    flow = into.copy()
    for part in parts:
        flow[:, part.rows] = maps_of(part, True)
    lat = np.linspace(frame.lat[0], frame.lat[1], weight.shape[0])
    lon = np.linspace(frame.lon[0], frame.lon[1], weight.shape[1])
    speed = false_current(flow, into, weight, lat, lon)
    mixed = speed[:, (weight > 0.0) & (weight < 1.0)]
    report = {}
    if mixed.size:
        rms = float(np.sqrt(np.mean(mixed**2)))
        report = {"false_current_rms": rms, "false_current_max": float(mixed.max())}
    return faded(flow, into, weight), report
