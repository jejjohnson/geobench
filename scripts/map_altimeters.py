"""Map sea level from real altimeters, and score the maps on one that was left out.

Each command reads an experiment of ``configs/mapping`` and writes under
``results/predictions/mapping/<experiment>/<run>/``, month by month, so that a run that
stops picks up at the month it had reached. With ``--store`` each month also goes to
Azure as soon as it is made::

    pixi run -e mapping python scripts/map_altimeters.py maps gulf_stream_2017 plain
    pixi run -e mapping python scripts/map_altimeters.py score gulf_stream_2017 plain

Two settings are for seas with a coast. ``land`` of an experiment names a netCDF map
that is true on land, where QG does not run and no map has a value. ``broad`` of a run
names another run of the experiment, an optimal interpolation of long scales: it maps
the rise and fall of the whole basin, and the run maps what is left of the passes.

``task`` of an experiment, or of one run, says which passes the map of a day may use
(`geobench.core.task`). A reanalysis makes the maps of a month at once. For an analysis
or a forecast each day is a fit of its own, whose passes are cut before anything reads
them, so the maps that a method starts from do not know the future either.

A wide ocean is mapped in patches: ``patches`` of an experiment cuts its grid into boxes
of one size in km, whose maps are joined. ``maps <experiment> <run>`` then maps every
patch with that run, and ``maps <experiment> classes`` each with the run of its class.
``fade`` says where the runs with QG give way to another. ``fallback`` says where a map
goes to no anomaly, and ``shrink`` fits a part of it. The keys are described in
``docs/design/patched_maps.md``.
"""

from __future__ import annotations

import copy
import functools
import hashlib
import itertools
import json
import os
import subprocess
from pathlib import Path
from typing import Any, NamedTuple

import cyclopts
import jax
import numpy as np
import xarray as xr
import yaml
from loguru import logger

from geobench.core.store import fetch_folder, store_folder
from geobench.core.task import Task, task_of
from geobench.kb.backends.geostack.altimeter_maps import centers
from geobench.kb.backends.geostack.patch_maps import (
    Fade,
    Frame,
    PatchedGrid,
    distance_from,
    facing,
    map_patch,
    on_cells,
    patch_classes,
    patch_frame,
    patched_grid,
    qg_frames,
    ramp,
)
from geobench.kb.backends.geostack.sea_level_qg import land_at, to_the_shore
from geobench.worlds.observers.altimeters import (
    average_passes,
    cut_passes,
    gridded_topography,
    read_passes,
)


jax.config.update("jax_enable_x64", True)

REPOSITORY = Path(__file__).resolve().parent.parent
CONFIGS = REPOSITORY / "configs" / "mapping"
RAW = REPOSITORY / "data" / "raw"
MAPS = REPOSITORY / "results" / "predictions" / "mapping"
METRICS = REPOSITORY / "results" / "metrics" / "mapping"

app = cyclopts.App(help="Map sea level from real altimeters, and score the maps.")


def experiment(name: str) -> dict[str, Any]:
    """The settings of an experiment."""
    return yaml.safe_load((CONFIGS / f"{name}.yaml").read_text(encoding="utf-8"))


def passes_of(
    settings: dict[str, Any], run: dict[str, Any], days: tuple[str, str]
) -> xr.Dataset:
    """The averaged points of every satellite that a run maps from, over some days."""
    folder = RAW / settings["record"]
    parts = []
    for mission in run.get("missions", settings["missions"]):
        path = folder / settings["passes"].format(mission=mission)
        without = settings.get("without", ())
        if whole := settings.get("read_once"):
            # every patch would read the file of the whole ocean again
            seen = _read_once(path, tuple(run["level"].items()), *whole)
            seen = cut_passes(seen, settings["box"], days, without=without)
        else:
            seen = read_passes(
                path, run["level"], box=settings["box"], days=days, without=without
            )
        if seen.sizes["points"]:
            parts.append(average_passes(seen, run["average"]))
    # no point where no satellite looked, such as under ice
    return xr.concat(parts, "points") if parts else seen


@functools.cache
def _read_once(path: Path, level: tuple, box: tuple, days: tuple) -> xr.Dataset:
    """The passes of a file that `make_maps` cuts for each patch of a period."""
    return read_passes(path, dict(level), box=dict(box), days=days)


def topography(settings: dict[str, Any], like: xr.DataArray) -> xr.DataArray:
    """The mean topography [m] on the cells of a map."""
    source = settings["topography"]
    if source is None:
        cells = like.isel(time=0, drop=True) if "time" in like.dims else like
        return xr.zeros_like(cells)
    with xr.open_dataset(RAW / settings["record"] / source["file"]) as file:
        total = sum(sign * file[name] for name, sign in source["level"].items())
        # some files hold one mean, and others a copy for each day; land has none
        first = total.isel(time=0, missing_dims="ignore").drop_vars(
            "time", errors="ignore"
        )
        mean = to_the_shore(first.transpose("lat", "lon").load())
    mean = facing(mean, like["lon"].values[[0, -1]])
    # the reference of a gridded file may lie above that of the passes
    mean = mean + source.get("offset", 0.0)
    # a cell on the edge of the box takes the nearest value
    inside = {
        axis: like[axis].clip(float(mean[axis].min()), float(mean[axis].max())).values
        for axis in ("lat", "lon")
    }
    at_cells = mean.interp(inside).transpose("lat", "lon")
    return at_cells.assign_coords(lat=like["lat"], lon=like["lon"])


def periods(settings: dict[str, Any]) -> dict[str, tuple[np.datetime64, np.datetime64]]:
    """The first and the last day of each file of maps: a window, or a month."""
    if "windows" in settings:
        return {
            name: (np.datetime64(first, "D"), np.datetime64(last, "D"))
            for name, (first, last) in settings["windows"].items()
        }
    first, last = (np.datetime64(day, "D") for day in settings["days"])
    one_month, one_day = np.timedelta64(1, "M"), np.timedelta64(1, "D")
    months = np.arange(first.astype("M8[M]"), last.astype("M8[M]") + one_month)
    return {
        str(month): (
            max(first, month.astype("M8[D]")),
            min(last, (month + one_month).astype("M8[D]") - one_day),
        )
        for month in months
    }


#: What decides what a map looks like. DVC writes to other files while it runs.
CODE = ("src", "scripts", "configs", "pyproject.toml", "pixi.lock")


def _git(*words: str) -> str:
    found = subprocess.run(
        ["git", *words], cwd=REPOSITORY, check=True, capture_output=True, text=True
    )
    return found.stdout.strip()


def commit() -> str:
    """The commit of this repository, marked when code or settings differ from it."""
    changed = _git("status", "--porcelain", "--", *CODE)
    return _git("rev-parse", "HEAD") + ("-dirty" if changed else "")


@functools.cache
def _code() -> str:
    """The commit and a digest of what differs from it, as they were at the first call.

    A run goes on with the code that it started with, whatever is committed meanwhile.
    """
    changes = _git("diff", "HEAD", "--", *CODE)
    return commit() + hashlib.sha256(changes.encode()).hexdigest()


#: The settings that change a map. The rest is about scores and figures, and `kept_days`
#: only about which days are made together.
OF_A_MAP = (
    "record",
    "box",
    "without",
    "grid",
    "passes",
    "missions",
    "topography",
    "land",
    "task",
    "lead_days",
    "group",
    "cell_km",
    "runs",
    "patches",
    "classes",
    "fade",
)

#: The run of an experiment that maps each patch with the run of its class.
BY_CLASS = "classes"


def _check_settings(folder: Path, resolved: dict[str, Any]) -> None:
    """Refuse to add maps to a folder whose maps were made with other settings."""
    path = folder / "resolved.yaml"
    # those of patches lie deeper
    if not path.exists() or not any(folder.rglob("*.nc")):
        return
    before = yaml.safe_load(path.read_text(encoding="utf-8"))
    # what maps from before these settings existed were made with
    unsaid = {"task": "reanalysis", "cell_km": 25.0}
    before, resolved = ({**unsaid, **each} for each in (before, resolved))
    changed = [key for key in OF_A_MAP if before.get(key) != resolved.get(key)]
    if changed:
        raise ValueError(
            f"the maps in {folder} were made with other {', '.join(changed)}: "
            "move them away, or give the run another name"
        )


def _field(path: str | Path, lon: Any) -> xr.DataArray:
    """A map from this repository, whose longitudes are counted as those of a range."""
    return facing(xr.load_dataarray(REPOSITORY / path), lon)


def _amplitude(settings: dict[str, Any], run: dict[str, Any]) -> xr.DataArray | None:
    if run.get("amplitude") is None:
        return None
    return _field(run["amplitude"], settings["box"]["lon"])


def _wide_topography(run: dict[str, Any]) -> xr.DataArray:
    return _field(run["wide"]["topography"], run["wide"]["lon"])


def _land(settings: dict[str, Any], run: dict[str, Any]) -> xr.DataArray | None:
    """Where there is land, True on `(lat, lon)`, or `None` without a file of it.

    A run may name its own, such as `null` to give QG open water everywhere.
    """
    path = run.get("land", settings.get("land"))
    return None if path is None else _field(path, settings["box"]["lon"])


def _widened(days: tuple[str, str], more: float) -> tuple[str, str]:
    margin = np.timedelta64(int(np.ceil(more)), "D")
    first, last = (np.datetime64(day, "D") for day in days)
    return str(first - margin), str(last + margin)


def passes_span(
    settings: dict[str, Any], run: dict[str, Any], days: tuple[str, str]
) -> tuple[str, str]:
    """The days whose passes a run needs for the maps of some days."""
    from geobench.kb.backends.geostack.qg_assimilation import covered_days

    if "broad" in run:
        rest = {key: value for key, value in run.items() if key != "broad"}
        days = passes_span(settings, rest, days)
        return _widened(days, settings["runs"][run["broad"]]["reach"])
    if "physics" in run:
        days = covered_days(days, **run["windows"])
    if "flow" in run or "nudging" in run:
        days = _widened(days, run["pad"])
    if "around" in run:
        run = settings["runs"][run["around"]]
        if "broad" in run:
            raise ValueError("give `broad` to the run itself, not to its `around`")
    return _widened(days, run["reach"])


def method_of(
    settings: dict[str, Any],
    run: dict[str, Any],
    days: tuple[str, str],
    *,
    shown: bool = False,
) -> Any:
    """The mapping method of a run.

    `shown` maps are the end of it, and an interpolation leaves out their land. The maps
    that another method builds on need a value in every cell.

    A run with `squares` maps a wide sea a square at a time, with what else it holds.

    A run with `broad` first maps the sea level that is as wide as the basin, with the
    run of that name, and what follows sees the rest.

    It is a 4D-Var if the run has `physics`, DYMOST if it has `flow`, BFN-QG if it has
    `nudging`, wave packets if it has `packets`, and Gaussian scales otherwise.
    """
    from geobench.kb.backends.geostack.altimeter_maps import (
        Blend,
        OptimalInterpolation,
    )
    from geobench.kb.backends.geostack.packet_maps import PacketInterpolation

    if "broad" in run:
        return _beside_broad(settings, run, days)
    if "squares" in run:
        return _in_squares(settings, run, days)
    if "physics" in run:
        return _assimilation(settings, run, days)
    if "flow" in run:
        return _carried(settings, run, days)
    if "nudging" in run:
        return _nudged(settings, run, days)
    shared = {
        "noise": run["noise"],
        "reach": run["reach"],
        "group": run.get("group", settings.get("group", 1)),
        "amplitude": _amplitude(settings, run),
        "days": days,
        "lon": settings["grid"]["lon"],
        "lat": settings["grid"]["lat"],
        "land": _land(settings, run) if shown else None,
        "curved": run.get("curved", False),
        "cell_km": settings.get("cell_km"),
    }
    if "packets" in run and ("waves" in run or "blend" in run):
        raise ValueError("a run with packets takes no waves and no blend")
    if "packets" not in run:
        blend = None
        if "blend" in run:
            variance = _field(run["blend"]["variance"], settings["box"]["lon"])
            blend = Blend(**{**run["blend"], "variance": variance})
        return OptimalInterpolation(
            waves=run.get("waves"),
            blend=blend,
            scales=run.get("scales", ()),
            drift=run.get("drift"),
            part=run.get("part"),
            **shared,
        )
    return PacketInterpolation(
        packets=run["packets"],
        shape=run.get("shape"),
        scales=run.get("scales", ()),
        box=settings["box"],
        **shared,
    )


def _beside_broad(
    settings: dict[str, Any], run: dict[str, Any], days: tuple[str, str]
) -> Any:
    from geobench.kb.backends.geostack.broad_maps import BesideBroad

    broad = settings["runs"][run["broad"]]
    rest = {key: value for key, value in run.items() if key != "broad"}
    # kept maps are of the whole passes, which what follows sees without the broad part
    beside = {key: value for key, value in settings.items() if key != "kept_days"}
    if "around" in broad or "broad" in broad:
        raise ValueError("a broad part is mapped by a run that builds on no other")
    for key in ("level", "missions"):
        if run.get(key) != broad.get(key):
            raise ValueError(f"a run and its broad part need the same {key}")
    if run["average"] not in (1, broad["average"]):
        raise ValueError("the points of a run cannot be averaged as its broad part is")
    # over every point that the run reads, in the whole box and to the end of the days
    box = {
        axis: [*settings["box"][axis], settings["grid"][axis][2]]
        for axis in ("lon", "lat")
    }
    around, span = {**settings, "grid": box}, passes_span(settings, rest, days)
    return BesideBroad(
        broad=_first_maps(around, broad, _widened(span, 1), run),
        method=method_of(beside, rest, days),
        average=broad["average"] // run["average"],
    )


def _first_maps(
    settings: dict[str, Any],
    first: dict[str, Any],
    days: tuple[str, str],
    run: dict[str, Any],
) -> Any:
    """The method of the maps that a run builds on, kept if the experiment asks.

    Kept maps know every pass around them, so a run that may not makes its own.
    """
    kept = "kept_days" in settings and all(
        task_of(each, settings).name == "reanalysis" for each in (first, run)
    )
    return (_KeptMaps if kept else method_of)(settings, first, days)


class _KeptMaps:
    """The maps that other runs build on, a block of days at a time, kept for the next.

    DYMOST and 4D-Var both take the same broad part out of the passes, and it is most of
    their time. Every setting of a sweep starts from the same maps `around`. A block
    reads its own passes, all that reach it, so what it holds does not depend on the run
    that asks first. Its folder is named by a digest of all the settings that change it.
    An experiment asks for this with ``kept_days``, the days of a block.
    """

    def __init__(
        self, settings: dict[str, Any], run: dict[str, Any], days: tuple[str, str]
    ) -> None:
        if task_of(run, settings).name != "reanalysis":
            raise ValueError("kept maps know every pass around them: a reanalysis only")
        # a block may reach past the days that `read_once` holds
        self.settings = {k: v for k, v in settings.items() if k != "read_once"}
        self.run, self.days = run, days

    def __call__(self, passes: xr.Dataset) -> xr.DataArray:
        length, (first, last) = self.settings["kept_days"], self.days
        start, end = (
            int(np.datetime64(day, "D").astype(int)) // length for day in (first, last)
        )
        blocks = [self._block(block * length) for block in range(start, end + 1)]
        return xr.concat(blocks, "time").sel(time=slice(first, last))

    def _block(self, start: int) -> xr.DataArray:
        length = self.settings["kept_days"]
        days = tuple(
            str(np.datetime64(day, "D")) for day in (start, start + length - 1)
        )
        path = MAPS / "kept" / self.digest() / f"{days[0]}.nc"
        if path.exists():
            return xr.load_dataarray(path)
        from geobench.kb.backends.geostack.altimeter_maps import centers

        seen = passes_of(self.settings, self.run, _widened(days, self.run["reach"]))
        if seen.sizes["points"]:
            maps = method_of(self.settings, self.run, days)(seen)
        else:
            # before the first pass and after the last, the best guess is no anomaly
            lon, lat = (centers(self.settings["grid"][axis]) for axis in ("lon", "lat"))
            time = (np.datetime64(start, "D") + np.arange(length)).astype("M8[ns]")
            maps = xr.DataArray(
                0.0, {"time": time, "lat": lat, "lon": lon}, ("time", "lat", "lon")
            )
        path.parent.mkdir(parents=True, exist_ok=True)
        # another run may make the same block now, and the two are the same
        partial = path.with_suffix(f".{os.getpid()}")
        maps.to_netcdf(partial)
        os.replace(partial, path)
        return maps

    def digest(self) -> str:
        from pipekit_train.data import hash_config

        kept = ("record", "box", "without", "passes", "missions", "group", "kept_days")
        chosen = {key: self.settings[key] for key in kept if key in self.settings}
        # the grid of a run with QG holds its topography too
        chosen["grid"] = {key: self.settings["grid"][key] for key in ("lon", "lat")}
        folder = RAW / self.settings["record"]
        missions = self.run.get("missions", self.settings["missions"])
        paths = [folder / self.settings["passes"].format(mission=m) for m in missions]
        # maps of other code or of other tracks are not these
        made_of = {"code": _code(), "bytes": [path.stat().st_size for path in paths]}
        if self.run.get("amplitude") is not None:
            field = (REPOSITORY / self.run["amplitude"]).read_bytes()
            made_of["amplitude"] = hashlib.sha256(field).hexdigest()
        return hash_config("maps", {**chosen, **made_of, "run": self.run})[:10]

    def get_config(self) -> dict[str, Any]:
        """What the maps are identified by."""
        return {"kept": self.digest(), "days": self.days}


def _in_squares(
    settings: dict[str, Any], run: dict[str, Any], days: tuple[str, str]
) -> Any:
    from geobench.kb.backends.geostack.square_maps import InSquares

    whole = {key: value for key, value in run.items() if key != "squares"}

    def method(grid: dict[str, Any], wide: dict[str, Any]) -> Any:
        one = {**whole, "wide": {**run["wide"], **wide}}
        return method_of({**settings, "grid": grid}, one, days)

    return InSquares(
        method_of=method,
        days=days,
        lon=settings["grid"]["lon"],
        lat=settings["grid"]["lat"],
        wide=run["wide"],
        land=_land(settings, {}),
        **run["squares"],
    )


def _assimilation(
    settings: dict[str, Any], run: dict[str, Any], days: tuple[str, str]
) -> Any:
    from geobench.kb.backends.geostack.qg_assimilation import (
        ReducedOrderQG,
        covered_days,
    )

    first = settings["runs"][run["around"]]
    for key in ("level", "average", "missions"):
        if run.get(key) != first.get(key):
            raise ValueError(f"a run and the one it is around need the same {key}")
    windows = run["windows"]
    wide = {**settings, "grid": run["wide"]}
    around = _first_maps(wide, first, covered_days(days, **windows), run)
    return ReducedOrderQG(
        around=around,
        topography=_wide_topography(run),
        prior=run["prior"],
        noise=run["noise"],
        window=windows["window"],
        overlap=windows["overlap"],
        **run["physics"],
        **run["descent"],
        days=days,
        lon=settings["grid"]["lon"],
        lat=settings["grid"]["lat"],
        land=_land(settings, run),
    )


def _carried(
    settings: dict[str, Any], run: dict[str, Any], days: tuple[str, str]
) -> Any:
    from geobench.kb.backends.geostack.dynamic_maps import (
        DynamicInterpolation,
        FlowSmoother,
    )

    first = settings["runs"][run["around"]]
    for key in ("level", "average", "missions"):
        if run.get(key) != first.get(key):
            raise ValueError(f"a run and the one it is around need the same {key}")
    wide = {**settings, "grid": run["wide"]}
    shared = {
        "around": _first_maps(wide, first, _widened(days, run["pad"]), run),
        "topography": _wide_topography(run),
        "noise": run["noise"],
        "days": days,
        "lon": settings["grid"]["lon"],
        "lat": settings["grid"]["lat"],
        "land": _land(settings, run),
        **run["flow"],
    }
    if "error" in run:
        return DynamicInterpolation(**run["error"], **shared)
    return FlowSmoother(scales=run["scales"], repeats=run["repeats"], **shared)


def _nudged(
    settings: dict[str, Any], run: dict[str, Any], days: tuple[str, str]
) -> Any:
    from geobench.kb.backends.geostack.nudged_maps import NudgedQG

    first = settings["runs"][run["around"]]
    if run["average"] != 1:
        raise ValueError("a run with nudging averages its points by itself")
    for key in ("level", "missions"):
        if run.get(key) != first.get(key):
            raise ValueError(f"a run and the one it is around need the same {key}")
    wide = {**settings, "grid": run["wide"]}
    return NudgedQG(
        around=_first_maps(wide, first, _widened(days, run["pad"]), run),
        topography=_wide_topography(run),
        average={"around": first["average"], "pull": run["points"]},
        **run["nudging"],
        days=days,
        lon=settings["grid"]["lon"],
        lat=settings["grid"]["lat"],
        land=_land(settings, run),
    )


def anomaly_maps(
    settings: dict[str, Any], run: dict[str, Any], days: tuple[str, str]
) -> xr.DataArray:
    """The maps of the anomaly of some days, each from the passes its task allows."""
    task = task_of(run, settings)
    if task.name == "reanalysis":
        passes = passes_of(settings, run, passes_span(settings, run, days))
        logger.info(f"{days[0]} to {days[1]}: {passes.sizes['points']} points")
        return _mapped(settings, run, days, passes)
    first, last = (np.datetime64(day, "D") for day in days)
    maps = []
    for day in np.arange(first, last + 1):
        end = task.last(day)
        fitted = (str(day - _days_before(run)), str(day))
        start, _ = passes_span(settings, run, fitted)
        passes = passes_of(settings, run, (start, str(end)))
        passes = passes.isel(points=passes["time"].values <= end)
        logger.info(f"{day}: {passes.sizes['points']} points up to {end}")
        found = _mapped(settings, run, fitted, passes)
        maps.append(found.sel(time=[day.astype("M8[ns]")]))
        # every day compiles its own code, which holds arrays
        jax.clear_caches()
    return xr.concat(maps, "time")


def _mapped(
    settings: dict[str, Any],
    run: dict[str, Any],
    days: tuple[str, str],
    passes: xr.Dataset,
) -> xr.DataArray:
    if passes.sizes["points"] or "patches" not in settings:
        return method_of(settings, run, days, shown=True)(passes)
    # no anomaly in a patch that no satellite saw
    first, last = (np.datetime64(day, "D") for day in days)
    axes = {
        "time": np.arange(first, last + 1).astype("M8[ns]"),
        **{name: centers(settings["grid"][name]) for name in ("lat", "lon")},
    }
    return xr.DataArray(np.zeros([len(axis) for axis in axes.values()]), axes)


def _days_before(run: dict[str, Any]) -> int:
    """The days to map before the one that is asked for, when none may come after.

    Windows of 4D-Var lie around the days to map. With as many days before the last as
    one window holds, the last is as near the end of its window as `pad` allows, and
    the window is filled with days that have passes.
    """
    if "physics" not in run:
        return 0
    windows = run["windows"]
    return max(0, windows["window"] - 2 * windows["pad"])


@app.command
def maps(
    name: str,
    run: str,
    *,
    only: str | None = None,
    store: bool = False,
    fetch: bool = False,
) -> None:
    """Make the daily maps of a run, one file per month or window.

    Args:
        name: The experiment.
        run: One of its runs, or ``classes`` to give each patch the run of its class.
        only: Only these months or windows, such as ``2017-01,2017-02``.
        store: Whether to copy each file to Azure when it is made.
        fetch: Whether to take the files that Azure has first, and make only the rest.
            It needs a run without maps here, so that two sets never mix.
    """
    folder, study = MAPS / name / run, f"{name}/runs/{run}"
    if fetch:
        if folder.exists():
            raise ValueError(f"{folder} is here already: move it away to fetch it")
        # under another name until all of it is here
        arriving = folder.with_name(f"{run}.partial")
        fetched = fetch_folder(study, arriving)
        if fetched:
            arriving.rename(folder)
        logger.info(f"{name}/{run}: {len(fetched)} files from Azure")
    make_maps(
        experiment(name),
        run,
        folder,
        only=None if only is None else only.split(","),
        study=study if store else None,
    )


def make_maps(
    settings: dict[str, Any],
    run: str,
    folder: Path,
    *,
    only: list[str] | None = None,
    study: str | None = None,
) -> None:
    """Make the maps of a run that its folder does not have yet.

    Args:
        settings: The experiment.
        run: One of its runs.
        folder: Where the maps go, with the settings and the commit of each file.
        only: Only these months or windows.
        study: Where each file is copied to on Azure when it is made.
    """
    chosen = settings_of(settings, run)
    task = task_of(chosen, settings)
    left_aside = ("starts", "sweeps")
    kept = {key: value for key, value in settings.items() if key not in left_aside}
    names = runs_behind(settings, run)
    resolved = {**kept, "runs": {each: settings["runs"][each] for each in names}}
    _check_settings(folder, resolved)
    plan = patch_plan(settings, run)
    folder.mkdir(parents=True, exist_ok=True)
    # the code that runs, whatever is committed in the hours until it ends
    code = commit()
    for period, (start, end) in periods(settings).items():
        path = folder / f"{period}.nc"
        if path.exists():
            _check_days(path, start, end)
            if _fall_back_again(path, settings, run, plan, code):
                _write_settings(folder, resolved)
                logger.info(f"{folder.name} {period}: another fallback")
                if study is not None:
                    store_folder(folder, study)
            continue
        if only is not None and period not in only:
            continue
        days = (str(start), str(end))
        if plan is None:
            anomaly = anomaly_maps(settings, chosen, days)
        else:
            _write_settings(folder, resolved)
            each = folder / "patches" / period
            anomaly = patched_maps(settings, run, plan, days, each, code)
        made = with_fallback(settings, run, plan, anomaly)
        # a run that is stopped while it writes leaves no half file behind
        partial = path.with_suffix(".partial")
        made.to_netcdf(partial, encoding={v: {"zlib": True} for v in made})
        # the settings of the maps go first, and only with a map to come
        _write_settings(folder, resolved)
        _note(folder, period, run, task, code)
        os.replace(partial, path)
        logger.info(f"{folder.name} {period}: {task}")
        if study is not None:
            store_folder(folder, study)
        # compiled code holds the arrays of a 4D-Var window, about 0.5 GB of them
        jax.clear_caches()


def _write_settings(folder: Path, resolved: dict[str, Any]) -> None:
    text = yaml.safe_dump(resolved, sort_keys=False)
    (folder / "resolved.yaml").write_text(text)


def settings_of(settings: dict[str, Any], run: str) -> dict[str, Any]:
    """The settings of a run, none for the one that takes those of each class."""
    if run == BY_CLASS and BY_CLASS in settings:
        return {}
    return settings["runs"][run]


def _of_patches(settings: dict[str, Any], run: str) -> list[str]:
    """The runs that map the patches of a run: itself, or those of the classes."""
    if run == BY_CLASS and BY_CLASS in settings:
        return [each["run"] for each in settings[BY_CLASS].values()]
    return [run]


def on_qg(run: dict[str, Any]) -> bool:
    """Whether quasi-geostrophic flow makes the maps of a run."""
    return any(key in run for key in ("physics", "flow", "nudging"))


def _mapping_cells(settings: dict[str, Any], run: str) -> list[str]:
    """The runs whose own maps end up in those of a run: with a fade of QG, also the
    one that it gives way to."""
    names = _of_patches(settings, run)
    if "fade" in settings and any(on_qg(settings["runs"][each]) for each in names):
        names = [*names, settings["fade"]["into"]]
    return names


def _missions(settings: dict[str, Any], run: str) -> list[list[str]]:
    """The satellites of each run behind the maps of a run."""
    return [
        settings["runs"][name].get("missions", settings["missions"])
        for name in runs_behind(settings, run)
    ]


def runs_behind(settings: dict[str, Any], run: str) -> list[str]:
    """The names of all runs whose settings change the maps of a run."""
    names = _mapping_cells(settings, run)
    # a run with QG starts from the maps of another, whose settings change it too
    behind = [
        settings["runs"][name][key]
        for name in names
        for key in ("around", "broad")
        if key in settings["runs"][name]
    ]
    return list(dict.fromkeys([*names, *behind]))


class PatchPlan(NamedTuple):
    """How the ocean of an experiment is cut.

    Attributes:
        grid: The grid and its patches.
        boxes: The cells of each patch.
        classes: The class of each patch, ``all`` in an experiment without classes.
        fade: Where the runs with QG give way, or `None`.
    """

    grid: PatchedGrid
    boxes: dict[str, Any]
    classes: dict[str, str]
    fade: Fade | None


def patch_plan(settings: dict[str, Any], run: str) -> PatchPlan | None:
    """The patches of an experiment, `None` for one that is mapped as a whole.

    Raises:
        ValueError: If there are classes or a fade without patches, or runs that differ
            in what every patch needs the same.
    """
    if "patches" not in settings:
        if extra := [key for key in ("classes", "fade") if key in settings]:
            raise ValueError(f"{' and '.join(extra)} need patches")
        return None
    # the maps are made, and scored, as those of one task
    whole = task_of(settings_of(settings, run), settings)
    for name in _mapping_cells(settings, run):
        if task_of(settings["runs"][name], settings) != whole:
            raise ValueError(f"{name} has a task of its own: the patches need the same")
    levels = [settings["runs"][name]["level"] for name in runs_behind(settings, run)]
    if any(level != levels[0] for level in levels):
        raise ValueError("the runs of the patches need the same level")
    if len({frozenset(each) for each in _missions(settings, run)}) > 1:
        raise ValueError("the runs of the patches need the same missions")

    cut = dict(settings["patches"])
    variance = cut.pop("variance", None)
    cut.pop("margin_km")
    axes = settings["grid"]
    lat, lon = centers(axes["lat"]), centers(axes["lon"])
    land = _land(settings, {})
    sea = None if land is None else ~land_at(land, lat, lon)
    grid = patched_grid(axes["lon"], axes["lat"], sea=sea, **cut)
    boxes = grid.boxes()

    def away_from(places: np.ndarray) -> xr.DataArray:
        """The distance from the places of the grid that are True [km]."""
        return distance_from(
            xr.DataArray(places, {"lat": lat, "lon": lon}, ("lat", "lon"))
        )

    classes = dict.fromkeys(boxes, "all")
    if rules := settings.get(BY_CLASS):
        if variance is not None:
            variance = on_cells(_field(variance, axes["lon"]), lat, lon).values
        by_coast = sea is not None and any(
            "coast_km" in rule for rule in rules.values()
        )
        classes = patch_classes(
            boxes,
            rules,
            sea=sea,
            variance=variance,
            to_land=away_from(~sea).values if by_coast else None,
        )
    fade = None
    if "fade" in settings:
        shallow, near_shallow = settings["fade"].get("shallow"), None
        if shallow is not None:
            depth = on_cells(_field(shallow["file"], axes["lon"]), lat, lon).values
            # land, where the depth is not known, counts as shallow
            distance = away_from(~(depth > shallow["below_m"]))
            near_shallow = ramp(distance, shallow["over_km"]).values
        fade = Fade(
            settings["fade"]["qg"], settings["fade"].get("poleward"), near_shallow
        )
    return PatchPlan(grid, boxes, classes, fade)


def patched_maps(
    settings: dict[str, Any],
    run: str,
    plan: PatchPlan,
    days: tuple[str, str],
    folder: Path,
    code: str,
) -> xr.DataArray:
    """The maps of some days, patch by patch. Those that are there are not made again.

    Args:
        settings: The experiment.
        run: One of its runs, or ``classes``.
        plan: The patches, from `patch_plan`.
        days: The first and the last day.
        folder: Where the maps of each patch go, with a manifest that says what it was
            made with.
        code: The commit that makes them.

    Returns:
        The joined maps of the anomaly.
    """
    folder.mkdir(parents=True, exist_ok=True)
    first, last = (np.datetime64(day, "D") for day in days)
    dates = np.arange(first, last + 1).astype("M8[ns]")
    behind = [settings["runs"][name] for name in runs_behind(settings, run)]
    # each file of passes is read once for all patches, over the days of every run
    spans = [
        passes_span(settings, each, (str(first - _days_before(each)), str(last)))
        for each in behind
    ]
    span = (min(start for start, _ in spans), max(end for _, end in spans))
    box = tuple((name, tuple(ends)) for name, ends in settings["box"].items())
    settings = {**settings, "read_once": (box, span)}

    for name, cells in plan.boxes.items():
        path = folder / f"{name}.nc"
        if path.exists():
            _check_days(path, first, last)
            continue
        by = settings[BY_CLASS][plan.classes[name]]["run"] if run == BY_CLASS else run
        chosen = settings["runs"][by]
        margin = settings["patches"]["margin_km"]
        frame = patch_frame(plan.grid, cells, settings["box"], margin)
        fade = None
        if plan.fade is not None and on_qg(chosen):
            size = settings["patches"]["size_km"]
            weight = plan.fade.of_patch(plan.grid, cells)
            fade = weight, qg_frames(frame, weight, plan.fade, settings["box"], size)

        def maps_of(part: Frame, by_method: bool, chosen: Any = chosen) -> np.ndarray:
            each = chosen if by_method else settings["runs"][settings["fade"]["into"]]
            if "wide" in each:
                each = {**each, "wide": part.cut(each["wide"])}
            here = {"grid": {"lon": part.lon, "lat": part.lat}, "box": part.box}
            found = anomaly_maps({**settings, **here}, each, days)
            return found.transpose("time", "lat", "lon").values

        values, report = map_patch(frame, maps_of, fade=fade)
        axes = {"time": dates, "lat": centers(frame.lat), "lon": centers(frame.lon)}
        made = xr.DataArray(values.astype("float32"), axes, name="sla")
        partial = path.with_suffix(".partial")
        made.to_netcdf(partial, encoding={"sla": {"zlib": True}})
        note = {
            "class": plan.classes[name],
            "run": by,
            "cells": cells.get_config(),
            "box": frame.box,
            **report,
            "git_commit": code,
        }
        manifest = {**_manifest(folder), name: note}
        (folder / "manifest.json").write_text(json.dumps(manifest, indent=1))
        os.replace(partial, path)
        logger.info(f"{folder.name} {name}: {by} {report or ''}")
        jax.clear_caches()
    _read_once.cache_clear()

    joined = plan.grid.join(
        (
            (cells, xr.load_dataarray(folder / f"{name}.nc").values)
            for name, cells in plan.boxes.items()
        ),
        days=dates.size,
    )
    axes = {"time": dates, "lat": plan.grid.lat, "lon": plan.grid.lon}
    return xr.DataArray(joined, axes, name="sla", attrs={"units": "m"})


def fallback_of(settings: dict[str, Any]) -> dict[str, Any]:
    """The part of ``fallback`` that changes a map, empty for an experiment without."""
    given = settings.get("fallback", {})
    return {
        key: given[key] for key in ("ice", "far_from_tracks", "shrink") if key in given
    }


def with_fallback(
    settings: dict[str, Any], run: str, plan: PatchPlan | None, anomaly: xr.DataArray
) -> xr.Dataset:
    """What a file of maps holds: the sea level ``ssh`` and its anomaly ``sla`` [m].

    With a ``fallback`` it also holds the maps before it, ``mapped`` [m], and ``kept``,
    the share that ice and the distance to the tracks leave of them. The anomaly is
    zero, and never missing, where nothing is left at sea.
    """
    from geobench.kb.backends.geostack.fallback_maps import shrunk
    from geobench.kb.backends.geostack.sea_level_qg import at_sea

    land, rule = _land(settings, settings_of(settings, run)), fallback_of(settings)
    more = {}
    if rule:
        mapped = anomaly.astype("float32")
        kept = _share_kept(settings, run, rule, mapped)
        anomaly = mapped.fillna(0.0) * kept
        if "shrink" in rule:
            anomaly = shrunk(_class_shares(plan, mapped), rule["shrink"]) * anomaly
        anomaly = anomaly.transpose("time", "lat", "lon")
        more = {"mapped": mapped, "kept": kept.astype("float32")}
    if land is not None:
        anomaly = at_sea(anomaly, land)
    level = (anomaly + topography(settings, anomaly)).astype("float32")
    made = xr.Dataset({"ssh": level, "sla": anomaly.astype("float32"), **more})
    if rule:
        made.attrs["fallback"] = json.dumps(rule, sort_keys=True)
    return made


def _class_shares(plan: PatchPlan | None, like: xr.DataArray) -> xr.DataArray:
    """The share of each class in each cell, all of one class without patches."""
    if plan is not None:
        return plan.grid.shares(plan.classes)
    whole = xr.ones_like(like.isel(time=0, drop=True), dtype=float)
    return whole.expand_dims({"class": ["all"]})


def _share_kept(
    settings: dict[str, Any], run: str, rule: dict[str, Any], like: xr.DataArray
) -> xr.DataArray:
    """What ice and the distance to the tracks leave of the maps, 0 to 1."""
    from geobench.kb.backends.geostack.fallback_maps import (
        away_from_ice,
        ice_share,
        near_tracks,
    )

    days, lat, lon = (like[name].values for name in ("time", "lat", "lon"))
    first_and_last = tuple(str(day) for day in days[[0, -1]].astype("M8[D]"))
    kept = xr.ones_like(like)
    if "ice" in rule:
        source = dict(rule["ice"])
        near = _widened(first_and_last, source["within_days"])
        with xr.open_dataset(REPOSITORY / source.pop("file")) as file:
            ice = ice_share(file["ice_conc"].sel(time=slice(*near)).load())
        kept = kept * away_from_ice(ice, days, lat, lon, **source)
    if "far_from_tracks" in rule:
        limits = rule["far_from_tracks"]
        chosen = settings["runs"][_of_patches(settings, run)[0]]
        # each point where it is: no mean of two on both sides of the date line
        near = _widened(first_and_last, limits["within_days"])
        passes = passes_of(settings, {**chosen, "average": 1}, near)
        task = task_of(settings_of(settings, run), settings)
        lead = None
        if task.name != "reanalysis":
            lead = np.timedelta64(task.lead_days or 0, "D")
        kept = kept * near_tracks(passes, days, lat, lon, lead=lead, **limits)
    return kept


def _fall_back_again(
    path: Path,
    settings: dict[str, Any],
    run: str,
    plan: PatchPlan | None,
    code: str,
) -> bool:
    """Give a file of maps the fallback of today, from the maps before it.

    Returns:
        Whether the file had another.
    """
    if _fallback_in(path) == fallback_of(settings):
        return False
    before = xr.load_dataset(path)
    made = with_fallback(settings, run, plan, before.get("mapped", before["sla"]))
    partial = path.with_suffix(".partial")
    made.to_netcdf(partial, encoding={v: {"zlib": True} for v in made})
    manifest = _manifest(path.parent)
    manifest["fallback_by"] = {**manifest.get("fallback_by", {}), path.stem: code}
    (path.parent / "manifest.json").write_text(json.dumps(manifest, indent=1))
    os.replace(partial, path)
    return True


def _fallback_in(path: Path) -> dict[str, Any]:
    with xr.open_dataset(path) as made:
        return json.loads(made.attrs.get("fallback", "{}"))


def _check_days(path: Path, start: np.datetime64, end: np.datetime64) -> None:
    """Refuse a file whose days are not those that the experiment gives its name."""
    with xr.open_dataset(path) as made:
        first, last = made["time"].values[[0, -1]].astype("M8[D]")
    if (first, last) != (start, end):
        raise ValueError(
            f"{path} holds {first} to {last}, not {start} to {end}: move it away"
        )


def _manifest(folder: Path) -> dict[str, Any]:
    """What is known of how the maps of a folder were made."""
    path = folder / "manifest.json"
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}


def _note(folder: Path, period: str, run: str, task: Task, code: str) -> None:
    """Write down which commit made a file of maps, beside those of the others."""
    before = _manifest(folder)
    # `git_commit` is of the files from before each had its own
    manifest = {
        **before,
        "run": run,
        "task": task.name,
        "lead_days": task.lead_days,
        "made_by": {**before.get("made_by", {}), period: code},
    }
    # new maps bring the fallback of the same commit
    manifest.get("fallback_by", {}).pop(period, None)
    (folder / "manifest.json").write_text(json.dumps(manifest, indent=1))


def commits_of(folder: Path) -> list[str]:
    """The commits that made the maps of a folder, or gave them another fallback."""
    manifest = _manifest(folder)
    known, whole = manifest.get("made_by", {}), manifest.get("git_commit", "unknown")
    periods_here = {path.stem for path in folder.glob("*.nc")}
    found = {known.get(period, whole) for period in periods_here}
    again = manifest.get("fallback_by", {})
    found |= {again[period] for period in periods_here & again.keys()}
    return sorted(found | {note["git_commit"] for note in _patch_notes(folder)})


def _patch_notes(folder: Path) -> list[dict[str, Any]]:
    """What the manifests of the patches say, for the months that are joined."""
    months = sorted(path.stem for path in folder.glob("*.nc"))
    manifests = [_manifest(folder / "patches" / month) for month in months]
    return [note for manifest in manifests for note in manifest.values()]


@app.command
def fit(name: str, start: str, *, store: bool = False) -> None:
    """Fit the scales of a covariance to the passes of the experiment's fit windows.

    It writes the fitted settings, which go into the experiment's ``runs`` by hand, so
    that the file says every number a map was made with.

    Args:
        name: The experiment.
        start: One of its ``starts``.
        store: Whether to copy the fit to Azure.
    """
    from geobench.kb.backends.geostack.altimeter_maps import amplitude_map, fit_scales
    from geobench.kb.backends.geostack.packet_maps import fit_packets

    settings = experiment(name)
    first, options = dict(settings["starts"][start]), settings["fit"]
    if "fitted_in" in first:
        settings = {**settings, "box": first.pop("fitted_in")}
    # a start may say its own
    every, max_steps = (first.pop(key, options[key]) for key in ("every", "max_steps"))
    windows = [
        passes_of(settings, first, tuple(days)).isel(points=slice(None, None, every))
        for days in options["windows"]
    ]
    plane = method_of(settings, first, tuple(options["windows"][0])).plane()
    level = _amplitude(settings, first)
    shared = {
        "noise": first["noise"],
        "max_steps": max_steps,
        "amplitude": None if level is None else amplitude_map(level, plane),
    }
    if "packets" in first:
        packets, scales, noise, found = fit_packets(
            windows,
            plane,
            packets=first["packets"],
            shape=first.get("shape"),
            scales=first.get("scales", ()),
            box=settings["box"],
            spread=options["packet_spread"],
            lifetimes=first.get("fit_lifetimes", True),
            **shared,
        )
        fitted = {**first, "packets": packets, "noise": noise}
        fitted.pop("fit_lifetimes", None)
        if scales:
            fitted["scales"] = scales
    else:
        scales, drift, noise, found = fit_scales(
            windows,
            plane,
            scales=first["scales"],
            spread=first.get("spread", options["spread"]),
            drift=first.get("drift"),
            drift_spread=options["drift_spread"],
            waves=first.get("waves"),
            wave_spread=options["spread"],
            **shared,
        )
        fitted = {**first, "scales": scales, "noise": noise}
        fitted.pop("spread", None)
        if "waves" in first:
            fitted["waves"] = {
                key: np.exp(np.asarray(value)).tolist()
                for key, value in found.scales["log_waves"].items()
            }
        if drift is not None:
            fitted["drift"] = drift
    points = [window.sizes["points"] for window in windows]
    log_evidence = np.asarray(found.log_evidence).tolist()
    told = {
        "git_commit": commit(),
        "settings": fitted,
        "points": points,
        "log_evidence": log_evidence,
        "converged": bool(found.converged),
        "steps": found.n_steps,
    }
    folder = MAPS / name / "fits"
    folder.mkdir(parents=True, exist_ok=True)
    (folder / f"{start}.json").write_text(json.dumps(told, indent=1))
    logger.info(f"{start}: log evidence {sum(log_evidence):.1f}, {fitted}")
    if not found.converged:
        logger.warning(f"{start} stopped after {found.n_steps} steps, not converged")
    if store:
        store_folder(folder, f"{name}/fits")


@app.command(name="topography")
def grid_topography(name: str, path: Path, *, step: float = 0.125) -> None:
    """Grid the mean topography that the passes of an experiment carry, over their box.

    The runs around QG need it on a box wider than the file of the challenge.

    Args:
        name: The experiment, such as ``gulf_stream_2017``.
        path: Where it goes in this repository, the file that the runs name.
        step: The step of the grid [degrees].
    """
    settings = experiment(name)
    folder, box = RAW / settings["record"], settings["box"]
    # the points a little outside keep the edges from being extrapolated
    around = {axis: [low - 0.3, high + 0.3] for axis, (low, high) in box.items()}
    parts = [
        read_passes(
            folder / settings["passes"].format(mission=mission),
            {"mdt": 1},
            box=around,
            days=("1990-01-01", "2100-01-01"),
        )
        for mission in settings["missions"]
    ]
    lon, lat = (
        np.linspace(low, high, round((high - low) / step) + 1)
        for low, high in (box["lon"], box["lat"])
    )
    path = REPOSITORY / path
    path.parent.mkdir(parents=True, exist_ok=True)
    gridded_topography(xr.concat(parts, "points"), lon, lat).to_netcdf(path)


@app.command
def coast(name: str, mean: Path, land: Path) -> None:
    """Write the mean topography and the land of an experiment, for the runs with QG.

    Both come from the gridded topography of the experiment, which has no value on land,
    and cover its box with the step of its maps.

    Args:
        name: The experiment, such as ``mediterranean_2021``.
        mean: Where the topography goes in this repository. It has the value of the
            nearest sea on land.
        land: Where the land goes, 1 on land and 0 at sea.
    """
    settings = experiment(name)
    source, box = settings["topography"], settings["box"]
    lat, lon = (
        np.linspace(low, high, round((high - low) / settings["grid"][axis][2]) + 1)
        for axis, (low, high) in (("lat", box["lat"]), ("lon", box["lon"]))
    )
    like = xr.DataArray(
        np.zeros((lat.size, lon.size)), {"lat": lat, "lon": lon}, ("lat", "lon")
    )
    level = topography(settings, like)
    with xr.open_dataset(RAW / settings["record"] / source["file"]) as file:
        first = file[next(iter(source["level"]))]
        first = first.isel(time=0, missing_dims="ignore").transpose(..., "lat", "lon")
        missing = first.isnull().reindex_like(like, method="nearest").load()
    written = {mean: level.rename("mdt"), land: missing.rename("land")}
    for path, field in written.items():
        (REPOSITORY / path).parent.mkdir(parents=True, exist_ok=True)
        field.to_netcdf(REPOSITORY / path)


def task_of_maps(settings: dict[str, Any], run: str, folder: Path) -> Task:
    """The task that the maps of a run were made for."""
    # maps from before the manifest named a task go by the settings
    return task_of(_manifest(folder), settings_of(settings, run), settings)


def scored_level(settings: dict[str, Any], maps: xr.Dataset) -> xr.DataArray:
    """The level [m] of some maps that the judge of the experiment sees.

    `score.of` is `sla` where the judge is an anomaly, without a mean topography.
    """
    return maps[settings.get("score", {}).get("of", "ssh")]


def read_maps(folder: Path) -> xr.Dataset:
    """The maps of a run that are made so far."""
    paths = sorted(folder.glob("*.nc"))
    if not paths:
        raise FileNotFoundError(f"no maps in {folder} yet: make them with `maps`")
    return xr.concat([xr.load_dataset(path) for path in paths], "time").sortby("time")


def _all_maps(
    settings: dict[str, Any], run: str, folder: Path, *, besides: tuple[str, ...] = ()
) -> xr.Dataset:
    """The maps of every day of a run, with the fallback of today.

    Args:
        settings: The experiment.
        run: One of its runs.
        folder: Where its maps are.
        besides: The parts of the fallback that may differ.

    Raises:
        ValueError: If a file has another fallback, or days are missing.
    """

    def rule(fallback: dict[str, Any]) -> dict[str, Any]:
        return {key: value for key, value in fallback.items() if key not in besides}

    for path in folder.glob("*.nc"):
        if rule(_fallback_in(path)) != rule(fallback_of(settings)):
            raise ValueError(
                f"{path} has another fallback than today: run `maps` again"
            )
    made = read_maps(folder)
    # a missing day would be interpolated from its neighbours, and score badly
    asked = sum(
        int((last - first) / np.timedelta64(1, "D")) + 1
        for first, last in periods(settings).values()
    )
    if made.sizes["time"] != asked:
        raise ValueError(
            f"{run} has {made.sizes['time']} of {asked} days: map the rest"
        )
    return made


@app.command
def score(name: str, run: str, *, store: bool = False) -> None:
    """Score the maps of a run on the satellite that was left out.

    An experiment with windows gets a score for each, and their mean.

    Args:
        name: The experiment.
        run: One of its runs.
        store: Whether to copy the scores to Azure.
    """
    folder = MAPS / name / run
    scores = score_maps(experiment(name), run, folder)
    logger.info(f"{name}/{run}: {scores}")
    if store:
        store_folder(folder, f"{name}/runs/{run}")


def score_maps(settings: dict[str, Any], run: str, folder: Path) -> dict[str, Any]:
    """The scores of the maps in a folder and their task, written beside them."""
    from geobench.kb.backends.geostack.published_maps import score_along_track

    level = to_the_shore(scored_level(settings, _all_maps(settings, run, folder)))
    metrics = {"days": float(level.sizes["time"])}
    if "windows" in settings:
        rows = {
            key: score_along_track(
                level.sel(time=slice(*days)),
                left_out(settings, days),
                settings["score"].get("spectrum"),
            )
            for key, days in periods(settings).items()
        }
        metrics |= {
            f"{key}.{n}": v for key, row in rows.items() for n, v in row.items()
        }
        metrics |= {
            quantity: float(np.mean([row[quantity] for row in rows.values()]))
            for quantity in ("mu", "sigma", "wavelength", "rmse")
        }
    else:
        spectrum = settings["score"].get("spectrum")
        metrics |= score_along_track(level, left_out(settings), spectrum)
    if "regimes" in settings["score"]:
        metrics |= _by_regime(settings, folder)
    if faded := [note for note in _patch_notes(folder) if "false_current_max" in note]:
        # the current that the fades of QG make [m/s], over the patches that have one
        rms = [note["false_current_rms"] for note in faded]
        metrics["false_current_rms"] = float(np.sqrt(np.mean(np.square(rms))))
        metrics["false_current_max"] = max(note["false_current_max"] for note in faded)
    task = task_of_maps(settings, run, folder)
    scores = {"task": task.name, "lead_days": task.lead_days, **metrics}
    (folder / "scores.json").write_text(json.dumps(scores, indent=2) + "\n")
    return scores


def _by_regime(settings: dict[str, Any], folder: Path) -> dict[str, float]:
    """The scores of the anomaly by regime, and those of the maps before the fallback.

    The second have ``mapped.`` before their names.
    """
    from geobench.kb.backends.geostack.published_maps import score_by_regime

    regimes, made = settings["score"]["regimes"], read_maps(folder)
    lon = settings["grid"]["lon"]
    fields = {key: _field(regimes[key], lon) for key in ("distance_km", "variance")}
    seen = {**settings, "score": {**settings["score"], "level": regimes["level"]}}
    track = xr.concat(
        [left_out(seen, days) for days in periods(settings).values()], "points"
    )
    metrics = {}
    for key, before in (("sla", ""), ("mapped", "mapped.")):
        if key in made:
            rows = score_by_regime(to_the_shore(made[key]), track, **fields)
            metrics |= {f"{before}{name}": value for name, value in rows.items()}
    return metrics


@app.command
def seams(name: str, run: str, *, whole: str | None = None) -> None:
    """Whether the maps of a run in patches show where the patches meet.

    It writes `seam_scores` of xrops over all periods to ``seams.json`` beside the maps:
    the root mean square of the difference between neighbours, the error on the
    satellite left out in the strips and inside, and by how much the first is larger.

    The strips may lie in water that is harder to map. Maps without patches tell: their
    error in the same strips has the excess of the place alone (``excess_whole``), and
    ``excess_shared`` is that of the joined maps at the points that both have.

    Args:
        name: The experiment.
        run: One of its runs, or ``classes``.
        whole: Maps of the same days without patches, as ``<experiment>/<run>``.

    Raises:
        ValueError: If the experiment has no patches, or `whole` is of another task.
    """
    from xrops.metrics import seam_scores

    from geobench.kb.backends.geostack.published_maps import on_track

    settings, folder = experiment(name), MAPS / name / run
    plan = patch_plan(settings, run)
    if plan is None:
        raise ValueError(f"{name} is not mapped in patches")
    level = scored_level(settings, _all_maps(settings, run, folder))
    others = None
    if whole is not None:
        name_of_whole, run_of_whole = whole.split("/")
        settings_of_whole = experiment(name_of_whole)
        tasks = [
            task_of_maps(settings, run, folder),
            task_of_maps(settings_of_whole, run_of_whole, MAPS / whole),
        ]
        if tasks[0] != tasks[1]:
            raise ValueError(f"{run} is a {tasks[0]} and {whole} a {tasks[1]}")
        others = scored_level(settings_of_whole, read_maps(MAPS / whole))
    parts, sampled, beside, tracks = [], [], [], []
    for period, days in periods(settings).items():
        here = level.sel(time=slice(*days))
        stored = (
            (
                cells,
                xr.load_dataarray(folder / "patches" / period / f"{patch}.nc").values,
            )
            for patch, cells in plan.boxes.items()
        )
        parts.append(
            here.copy(data=plan.grid.variance(stored, days=here.sizes["time"]))
        )
        tracks.append(left_out(settings, days))
        sampled.append(on_track(here, tracks[-1]))
        if others is not None:
            beside.append(on_track(others.sel(time=slice(*days)), tracks[-1]))
    seen, spread = xr.concat(tracks, "points")["ssh"], xr.concat(parts, "time")
    found = seam_scores(spread, xr.concat(sampled, "points"), seen)
    told = {
        "neighbour_rms": float(found["neighbour_rms"]),
        "excess": float(found["excess"]),
        **{
            f"rmse_{part}": float(found["rmse"].sel(part=part))
            for part in ("strip", "inside")
        },
    }
    if beside:
        joined, plain = (xr.concat(each, "points") for each in (sampled, beside))
        shared = (joined.notnull() & plain.notnull()).values
        for key, each in (("excess_shared", joined), ("excess_whole", plain)):
            level = seam_scores(spread, each[shared], seen[shared])["excess"]
            told[key] = float(level)
        told["whole"] = whole
    told = {"git_commit": commit(), **told}
    (folder / "seams.json").write_text(json.dumps(told, indent=1) + "\n")
    logger.info(f"{name}/{run}: {told}")


@app.command
def shrink(name: str, run: str, *, store: bool = False) -> None:
    """Fit how much of the maps to keep in each class, on a satellite left out.

    It writes ``shrink.json`` beside the maps, with the spread of each factor over
    redrawn weeks. The factors go into ``fallback`` of the experiment by hand, so that
    the file says every number a map was made with. The satellite of ``fallback: fit``
    may be neither the one that scores the maps nor one that made them.

    Args:
        name: The experiment.
        run: One of its runs, or ``classes``.
        store: Whether to copy the factors to Azure.
    """
    from geobench.kb.backends.geostack.fallback_maps import (
        Shrink,
        fit_shrink,
        refuse_judge,
    )
    from geobench.kb.backends.geostack.published_maps import on_track

    settings, folder = experiment(name), MAPS / name / run
    fit = settings["fallback"]["fit"]
    mapped = list(itertools.chain.from_iterable(_missions(settings, run)))
    for judge in _names(settings["score"]["mission"]):
        refuse_judge(fit["mission"], judge=judge, mapped=mapped)
    # the factors of today do not matter, since the fit goes back to before them
    made = _all_maps(settings, run, folder, besides=("shrink",))
    maps = made["mapped"] * made["kept"] if "mapped" in made else made["sla"]
    seen = {**settings, "score": fit}
    track = xr.concat(
        [left_out(seen, days) for days in periods(settings).values()], "points"
    )
    shares = _class_shares(patch_plan(settings, run), maps)
    names = [str(each) for each in shares["class"].values]
    # the class that makes most of a cell
    most = shares.argmax("class").astype(float)
    nearest = {"coords": ("lat", "lon"), "method": "nearest"}
    of_point = on_track(most, track, **nearest).values
    sampled = on_track(maps, track).values

    fits = {}
    for index, each in enumerate(names):
        held = (of_point == index) & np.isfinite(sampled)
        fits[each] = Shrink(0.0, np.nan, 0, 0)
        if held.any():
            fits[each] = fit_shrink(
                sampled[held],
                track["ssh"].values[held],
                track["time"].values[held],
                block_days=fit["block_days"],
                draws=fit["draws"],
                seed=fit["seed"],
            )
    factors = {
        each: round(found.told(fit["spreads"]), 3) for each, found in fits.items()
    }
    rows = {
        each: {
            "factor": found.factor,
            "spread": found.spread if np.isfinite(found.spread) else None,
            "points": found.points,
            "blocks": found.blocks,
        }
        for each, found in fits.items()
    }
    told = {
        "git_commit": commit(),
        "mission": fit["mission"],
        "shrink": factors,
        "fits": rows,
    }
    (folder / "shrink.json").write_text(json.dumps(told, indent=1))
    logger.info(f"{name}/{run} on {fit['mission']}: shrink: {factors}, from {rows}")
    if store:
        store_folder(folder, f"{name}/runs/{run}")


@app.command
def table(name: str, *runs: str) -> None:
    """Gather the scores of some runs, with the task and the commits of their maps.

    It writes ``results/metrics/mapping/<experiment>.json``, which is committed. What
    `compare` and `seams` found is beside the scores, where they ran.

    Args:
        name: The experiment.
        runs: The runs, in the order of the table.
    """
    rows = {}
    for run in runs:
        folder = MAPS / name / run
        path = folder / "scores.json"
        if not path.exists():
            raise FileNotFoundError(f"no scores of {run} yet: run `score {name} {run}`")
        scores = json.loads(path.read_text(encoding="utf-8"))
        rows[run] = {**scores, "git_commit": ", ".join(commits_of(folder))}
        gains = {
            each.stem.removeprefix("gain_over_"): {
                **found["all"],
                "git_commit": found["git_commit"],
            }
            for each in sorted(folder.glob("gain_over_*.json"))
            for found in [json.loads(each.read_text())]
        }
        if gains:
            rows[run]["gain_over"] = gains
        if (folder / "seams.json").exists():
            rows[run]["seams"] = json.loads((folder / "seams.json").read_text())
    path = METRICS / f"{name}.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(rows, indent=2) + "\n")
    for run, row in rows.items():
        logger.info(
            f"{run:16} {row['task']:10} mu {row['mu']:.3f}, sigma {row['sigma']:.3f}, "
            f"{row['wavelength']:.0f} km"
        )


@app.command
def sweep(name: str, which: str, *, store: bool = False) -> None:
    """Map and score a run at every setting of a grid, and skip those that are done.

    An experiment lists its sweeps, each with a ``run`` and a ``grid`` of settings::

        sweeps:
          lifetimes: {run: qg_loud, grid: {prior.days: [10.0, 20.0]}}

    Every setting has a folder with its maps, its settings and its scores, named by a
    digest of the settings, and ``table.json`` gathers them. A sweep that is stopped
    goes on where it was. Only an experiment with tuning ``windows`` can be swept: a
    satellite that scores a benchmark is looked at once for each method.

    Args:
        name: The experiment.
        which: One of its ``sweeps``.
        store: Whether to copy each file to Azure when it is made.

    Raises:
        ValueError: If the experiment has no tuning windows.
    """
    from pipekit_train.data import hash_config
    from pipekit_train.sweep import ParameterGrid

    settings = experiment(name)
    if "windows" not in settings:
        raise ValueError(f"{name} is a benchmark, not made for tuning: sweep another")
    chosen = settings["sweeps"][which]
    run, folder, rows = chosen["run"], MAPS / name / "sweeps" / which, []
    for values in ParameterGrid(chosen["grid"]):
        moved = {**settings["runs"], run: with_values(settings["runs"][run], values)}
        here = folder / hash_config(run, values)[:10]
        study = f"{name}/sweeps/{which}/{here.name}" if store else None
        tried = {**settings, "runs": moved}
        # also for a setting that is done, since it refuses maps of other settings
        make_maps(tried, run, here, study=study)
        # always, since it is cheap beside the maps, and those may be new
        scores = score_maps(tried, run, here)
        if study is not None:
            store_folder(here, study)
        commits = ", ".join(commits_of(here))
        rows.append({"settings": values, **scores, "git_commit": commits})
        logger.info(f"{which} {values}: mu {scores['mu']:.4f}")
        (folder / "table.json").write_text(json.dumps(rows, indent=1) + "\n")


def with_values(run: dict[str, Any], values: dict[str, Any]) -> dict[str, Any]:
    """A run with some settings changed, each named by its keys with dots between.

    Raises:
        KeyError: If the run has no such setting, which a spelling mistake would make.
    """
    changed = copy.deepcopy(run)
    for name, value in values.items():
        *path, last = name.split(".")
        inner = changed
        for key in path:
            inner = inner[key]
        if last not in inner:
            raise KeyError(f"the run has no setting {name}")
        inner[last] = value
    return changed


@app.command
def compare(name: str, first: str, second: str) -> None:
    """How much better the second run is than the first, on the same points.

    It logs the gain in μ over the days of each period, and writes the `track_gain` of
    all of them, and of each, to ``gain_over_<first>.json`` in the folder of the second,
    with the experiment of the first before its run if it is another. How the days are
    redrawn for its range is `gain` in the `score` of the experiment, and one without it
    gets the log alone.

    Args:
        name: The experiment, whose days and satellite count.
        first: One of its runs, such as the one without a change, or one of another
            experiment as ``<experiment>/<run>``.
        second: Another, such as the one with it.

    Raises:
        ValueError: If the two were made for different tasks.
    """
    from geobench.kb.backends.geostack.published_maps import (
        along_track_report,
        track_gain,
    )

    settings = experiment(name)
    both = [
        tuple(run.split("/")) if "/" in run else (name, run) for run in (first, second)
    ]
    tasks = [
        task_of_maps(experiment(each), run, MAPS / each / run) for each, run in both
    ]
    if tasks[0] != tasks[1]:
        raise ValueError(
            f"{first} is a {tasks[0]} and {second} a {tasks[1]}: their maps know "
            "different passes, so their scores do not compare"
        )
    levels = [
        to_the_shore(scored_level(experiment(each), read_maps(MAPS / each / run)))
        for each, run in both
    ]
    errors = {}
    for period, days in periods(settings).items():
        track = left_out(settings, days)
        before, after = (
            along_track_report(
                level.sel(time=slice(*days)), track, settings["score"].get("spectrum")
            )
            for level in levels
        )
        gain = (after["score_t"] - before["score_t"]).values
        gain = gain[np.isfinite(gain)]
        error = gain.std(ddof=1) / np.sqrt(gain.size)
        logger.info(
            f"{period}: {second} − {first} = {gain.mean():+.4f} ± {error:.4f} in μ, "
            f"better on {np.mean(gain > 0):.0%} of {gain.size} days"
        )
        errors[period] = [each["sampled"] - each["seen"] for each in (before, after)]
    redrawn = settings["score"].get("gain")
    if redrawn is None:
        return
    gains = {period: track_gain(*pair, **redrawn) for period, pair in errors.items()}
    pairs = zip(*errors.values(), strict=True)
    gains["all"] = track_gain(*(xr.concat(each, "points") for each in pairs), **redrawn)
    told = json.dumps({"git_commit": commit(), **gains}, indent=1)
    each, run = both[1]
    before = both[0][1] if both[0][0] == each else "_".join(both[0])
    (MAPS / each / run / f"gain_over_{before}.json").write_text(told + "\n")
    logger.info(f"all: {gains['all']}")


def _names(mission: str | list[str]) -> list[str]:
    """The names of a satellite, which has another one in each orbit."""
    return [mission] if isinstance(mission, str) else mission


def left_out(settings: dict[str, Any], days: Any = None) -> xr.Dataset:
    """The points that score the maps, as ``ssh`` over ``points``."""
    scored = settings["score"]
    folder = RAW / settings["record"]
    days = settings["days"] if days is None else [str(day) for day in days]
    seen = xr.concat(
        [
            read_passes(
                folder / settings["passes"].format(mission=mission),
                scored["level"],
                box=scored["box"],
                days=days,
                without=settings.get("without", ()),
            )
            for mission in _names(scored["mission"])
        ],
        "points",
    )
    skipped = np.array(scored.get("skip", []), "datetime64[D]")
    kept = ~np.isin(seen["time"].values.astype("datetime64[D]"), skipped)
    return seen.isel(points=kept).rename(level="ssh")


if __name__ == "__main__":
    app()
