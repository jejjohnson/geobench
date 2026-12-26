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
"""

from __future__ import annotations

import copy
import json
import os
import subprocess
from pathlib import Path
from typing import Any

import cyclopts
import jax
import numpy as np
import xarray as xr
import yaml
from loguru import logger

from geobench.core.store import fetch_folder, store_folder
from geobench.core.task import Task, task_of
from geobench.kb.backends.geostack.sea_level_qg import to_the_shore
from geobench.worlds.observers.altimeters import (
    average_passes,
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
        seen = read_passes(
            folder / settings["passes"].format(mission=mission),
            run["level"],
            box=settings["box"],
            days=days,
            without=settings.get("without", ()),
        )
        parts.append(average_passes(seen, run["average"]))
    # without any point, the dataset still says so
    held = [part for part in parts if part.sizes["points"]]
    return xr.concat(held or parts[:1], "points")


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


def commit() -> str:
    """The commit of this repository, marked when code or settings differ from it."""

    def git(*words: str) -> str:
        found = subprocess.run(
            ["git", *words], cwd=REPOSITORY, check=True, capture_output=True, text=True
        )
        return found.stdout.strip()

    changed = git("status", "--porcelain", "--", *CODE)
    return git("rev-parse", "HEAD") + ("-dirty" if changed else "")


#: The settings that change a map. The rest is about scores and figures, and `kept_days`
#: only about which days share a solve.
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
    "runs",
)


def _check_settings(folder: Path, resolved: dict[str, Any]) -> None:
    """Refuse to add maps to a folder whose maps were made with other settings."""
    path = folder / "resolved.yaml"
    if not path.exists() or not any(folder.glob("*.nc")):
        return
    before = yaml.safe_load(path.read_text(encoding="utf-8"))
    # maps from before the setting existed are a reanalysis
    before, resolved = ({"task": "reanalysis", **each} for each in (before, resolved))
    changed = [key for key in OF_A_MAP if before.get(key) != resolved.get(key)]
    if changed:
        raise ValueError(
            f"the maps in {folder} were made with other {', '.join(changed)}: "
            "move them away, or give the run another name"
        )


def _amplitude(run: dict[str, Any]) -> xr.DataArray | None:
    if run.get("amplitude") is None:
        return None
    return xr.open_dataarray(REPOSITORY / run["amplitude"]).load()


def _land(settings: dict[str, Any], run: dict[str, Any]) -> xr.DataArray | None:
    """Where there is land, True on `(lat, lon)`, or `None` without a file of it.

    A run may name its own, such as `null` to give QG open water everywhere.
    """
    path = run.get("land", settings.get("land"))
    return None if path is None else xr.load_dataarray(REPOSITORY / path)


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

    A run with `patches` maps a wide sea a patch at a time, with what else it holds.

    A run with `broad` first maps the sea level that is as wide as the basin, with the
    run of that name, and what follows sees the rest.

    It is a 4D-Var if the run has `physics`, DYMOST if it has `flow`, BFN-QG if it has
    `nudging`, wave packets if it has `packets`, and Gaussian scales otherwise.
    """
    from geobench.kb.backends.geostack.altimeter_maps import OptimalInterpolation
    from geobench.kb.backends.geostack.packet_maps import PacketInterpolation

    if "broad" in run:
        return _beside_broad(settings, run, days)
    if "patches" in run:
        return _patched(settings, run, days)
    if "physics" in run:
        return _assimilation(settings, run, days)
    if "flow" in run:
        return _carried(settings, run, days)
    if "nudging" in run:
        return _nudged(settings, run, days)
    shared = {
        "noise": run["noise"],
        "reach": run["reach"],
        "group": run.get("group", 1),
        "amplitude": _amplitude(run),
        "days": days,
        "lon": settings["grid"]["lon"],
        "lat": settings["grid"]["lat"],
        "land": _land(settings, run) if shown else None,
    }
    if "packets" not in run:
        return OptimalInterpolation(
            scales=run["scales"],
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
    make = _KeptMaps if "kept_days" in settings else method_of
    return BesideBroad(
        broad=make(around, broad, _widened(span, 1)),
        method=method_of(settings, rest, days),
        average=broad["average"] // run["average"],
    )


class _KeptMaps:
    """The maps of a broad part, a block of days at a time, kept for the next run.

    DYMOST and 4D-Var both take the same broad part out of the passes, and it is most of
    their time. A block reads its own passes, all that reach it, so what it holds does
    not depend on the run that asks first. Its folder is named by a digest of all the
    settings that change it. An experiment asks for this with ``kept_days``, the days of
    a block.
    """

    def __init__(
        self, settings: dict[str, Any], run: dict[str, Any], days: tuple[str, str]
    ) -> None:
        if task_of(run, settings).name != "reanalysis":
            raise ValueError("kept maps know every pass around them: a reanalysis only")
        self.settings, self.run, self.days = settings, run, days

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

        kept = ("record", "box", "without", "grid", "passes", "missions", "kept_days")
        chosen = {key: self.settings[key] for key in kept if key in self.settings}
        folder = RAW / self.settings["record"]
        missions = self.run.get("missions", self.settings["missions"])
        paths = [folder / self.settings["passes"].format(mission=m) for m in missions]
        # maps of other code or of other tracks are not these
        made_of = {"code": commit(), "bytes": [path.stat().st_size for path in paths]}
        return hash_config("broad", {**chosen, **made_of, "run": self.run})[:10]

    def get_config(self) -> dict[str, Any]:
        """What the maps are identified by."""
        return {"kept": self.digest(), "days": self.days}


def _patched(
    settings: dict[str, Any], run: dict[str, Any], days: tuple[str, str]
) -> Any:
    from geobench.kb.backends.geostack.patched_maps import Patched

    whole = {key: value for key, value in run.items() if key != "patches"}

    def method(grid: dict[str, Any], wide: dict[str, Any]) -> Any:
        one = {**whole, "wide": {**run["wide"], **wide}}
        return method_of({**settings, "grid": grid}, one, days)

    return Patched(
        method_of=method,
        days=days,
        lon=settings["grid"]["lon"],
        lat=settings["grid"]["lat"],
        wide=run["wide"],
        land=_land(settings, {}),
        **run["patches"],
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
    around = method_of(wide, first, covered_days(days, **windows))
    return ReducedOrderQG(
        around=around,
        topography=xr.load_dataarray(REPOSITORY / run["wide"]["topography"]),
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

    wide = {**settings, "grid": run["wide"]}
    shared = {
        "around": method_of(
            wide, settings["runs"][run["around"]], _widened(days, run["pad"])
        ),
        "topography": xr.load_dataarray(REPOSITORY / run["wide"]["topography"]),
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
        around=method_of(wide, first, _widened(days, run["pad"])),
        topography=xr.load_dataarray(REPOSITORY / run["wide"]["topography"]),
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
        return method_of(settings, run, days, shown=True)(passes)
    first, last = (np.datetime64(day, "D") for day in days)
    maps = []
    for day in np.arange(first, last + 1):
        end = task.last(day)
        fitted = (str(day - _days_before(run)), str(day))
        start, _ = passes_span(settings, run, fitted)
        passes = passes_of(settings, run, (start, str(end)))
        passes = passes.isel(points=passes["time"].values <= end)
        logger.info(f"{day}: {passes.sizes['points']} points up to {end}")
        found = method_of(settings, run, fitted, shown=True)(passes)
        maps.append(found.sel(time=[day.astype("M8[ns]")]))
        # every day compiles its own code, which holds arrays
        jax.clear_caches()
    return xr.concat(maps, "time")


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
        run: One of its runs.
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
    from geobench.kb.backends.geostack.sea_level_qg import at_sea

    chosen = settings["runs"][run]
    task = task_of(chosen, settings)
    left_aside = ("starts", "sweeps")
    kept = {key: value for key, value in settings.items() if key not in left_aside}
    # a run with QG starts from the maps of another, whose settings change it too
    names = [run, *(chosen[key] for key in ("around", "broad") if key in chosen)]
    resolved = {**kept, "runs": {each: settings["runs"][each] for each in names}}
    _check_settings(folder, resolved)
    folder.mkdir(parents=True, exist_ok=True)
    # the code that runs, whatever is committed in the hours until it ends
    code = commit()
    for period, (start, end) in periods(settings).items():
        path = folder / f"{period}.nc"
        if path.exists():
            _check_days(path, start, end)
            continue
        if only is not None and period not in only:
            continue
        anomaly = anomaly_maps(settings, chosen, (str(start), str(end)))
        if (land := _land(settings, chosen)) is not None:
            anomaly = at_sea(anomaly, land)
        level = (anomaly + topography(settings, anomaly)).astype("float32")
        made = xr.Dataset({"ssh": level, "sla": anomaly.astype("float32")})
        # a run that is stopped while it writes leaves no half file behind
        partial = path.with_suffix(".partial")
        made.to_netcdf(partial, encoding={v: {"zlib": True} for v in made})
        # the settings of the maps go first, and only with a map to come
        text = yaml.safe_dump(resolved, sort_keys=False)
        (folder / "resolved.yaml").write_text(text)
        _note(folder, period, run, task, code)
        os.replace(partial, path)
        logger.info(f"{folder.name} {period}: {task}")
        if study is not None:
            store_folder(folder, study)
        # compiled code holds the arrays of a 4D-Var window, about 0.5 GB of them
        jax.clear_caches()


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
    (folder / "manifest.json").write_text(json.dumps(manifest, indent=1))


def commits_of(folder: Path) -> list[str]:
    """The commits that made the maps of a folder."""
    manifest = _manifest(folder)
    known, whole = manifest.get("made_by", {}), manifest.get("git_commit", "unknown")
    return sorted({known.get(path.stem, whole) for path in folder.glob("*.nc")})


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
    first, options = settings["starts"][start], settings["fit"]
    windows = [
        passes_of(settings, first, tuple(days)).isel(
            points=slice(None, None, options["every"])
        )
        for days in options["windows"]
    ]
    plane = method_of(settings, first, tuple(options["windows"][0])).plane()
    level = _amplitude(first)
    shared = {
        "noise": first["noise"],
        "max_steps": options["max_steps"],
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
            **shared,
        )
        fitted = {**first, "scales": scales, "noise": noise}
        fitted.pop("spread", None)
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
    return task_of(_manifest(folder), settings["runs"][run], settings)


def scored_level(settings: dict[str, Any], folder: Path) -> xr.DataArray:
    """The level [m] of the maps in a folder that the judge of the experiment sees.

    `score.of` is `sla` where the judge is an anomaly, without a mean topography.
    """
    return read_maps(folder)[settings.get("score", {}).get("of", "ssh")]


def read_maps(folder: Path) -> xr.Dataset:
    """The maps of a run that are made so far."""
    paths = sorted(folder.glob("*.nc"))
    if not paths:
        raise FileNotFoundError(f"no maps in {folder} yet: make them with `maps`")
    return xr.concat([xr.load_dataset(path) for path in paths], "time").sortby("time")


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

    level = scored_level(settings, folder)
    # a missing day would be interpolated from its neighbours, and score badly
    asked = sum(
        int((last - first) / np.timedelta64(1, "D")) + 1
        for first, last in periods(settings).values()
    )
    if level.sizes["time"] != asked:
        raise ValueError(
            f"{run} has {level.sizes['time']} of {asked} days: map the rest"
        )
    level = to_the_shore(level)
    metrics = {"days": float(asked)}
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
    task = task_of_maps(settings, run, folder)
    scores = {"task": task.name, "lead_days": task.lead_days, **metrics}
    (folder / "scores.json").write_text(json.dumps(scores, indent=2) + "\n")
    return scores


@app.command
def table(name: str, *runs: str) -> None:
    """Gather the scores of some runs, with the task and the commits of their maps.

    It writes ``results/metrics/mapping/<experiment>.json``, which is committed.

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
    """How much better the second run is than the first, day by day on the same points.

    Args:
        name: The experiment.
        first: One of its runs, such as the one without a change.
        second: Another, such as the one with it.

    Raises:
        ValueError: If the two were made for different tasks.
    """
    from geobench.kb.backends.geostack.published_maps import along_track_report

    settings = experiment(name)
    tasks = [task_of_maps(settings, run, MAPS / name / run) for run in (first, second)]
    if tasks[0] != tasks[1]:
        raise ValueError(
            f"{first} is a {tasks[0]} and {second} a {tasks[1]}: their maps know "
            "different passes, so their scores do not compare"
        )
    levels = [
        to_the_shore(scored_level(settings, MAPS / name / run))
        for run in (first, second)
    ]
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


def left_out(settings: dict[str, Any], days: Any = None) -> xr.Dataset:
    """The points that score the maps, as ``ssh`` over ``points``."""
    scored = settings["score"]
    path = RAW / settings["record"] / settings["passes"].format(**scored)
    days = settings["days"] if days is None else [str(day) for day in days]
    seen = read_passes(
        path,
        scored["level"],
        box=scored["box"],
        days=days,
        without=settings.get("without", ()),
    )
    skipped = np.array(scored.get("skip", []), "datetime64[D]")
    kept = ~np.isin(seen["time"].values.astype("datetime64[D]"), skipped)
    return seen.isel(points=kept).rename(level="ssh")


if __name__ == "__main__":
    app()
