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
"""

from __future__ import annotations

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

from geobench.core import record
from geobench.core.store import store_folder
from geobench.worlds.observers.altimeters import (
    average_passes,
    fill_land,
    gridded_topography,
    read_passes,
)


jax.config.update("jax_enable_x64", True)

REPOSITORY = Path(__file__).resolve().parent.parent
CONFIGS = REPOSITORY / "configs" / "mapping"
RAW = REPOSITORY / "data" / "raw"
MAPS = REPOSITORY / "results" / "predictions" / "mapping"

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
        )
        if seen.sizes["points"]:
            parts.append(average_passes(seen, run["average"]))
    return xr.concat(parts, "points")


def topography(settings: dict[str, Any], like: xr.DataArray) -> xr.DataArray:
    """The mean topography [m] on the cells of a map."""
    source = settings["topography"]
    with xr.open_dataset(RAW / settings["record"] / source["file"]) as file:
        total = sum(sign * file[name] for name, sign in source["level"].items())
        # some files hold one mean, and others a copy for each day; land has none
        first = total.isel(time=0, missing_dims="ignore").drop_vars(
            "time", errors="ignore"
        )
        mean = fill_land(first.transpose("lat", "lon").load())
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


def commit() -> str:
    """The commit of this repository, marked when files differ from it."""
    command = ["git", "describe", "--always", "--dirty", "--abbrev=40"]
    found = subprocess.run(
        command, cwd=REPOSITORY, check=True, capture_output=True, text=True
    )
    return found.stdout.strip()


#: The settings that change a map. The rest is about scores and figures.
OF_A_MAP = (
    "record",
    "box",
    "grid",
    "passes",
    "missions",
    "topography",
    "land",
    "runs",
)


def _check_settings(folder: Path, resolved: dict[str, Any]) -> None:
    """Refuse to add maps to a folder whose maps were made with other settings."""
    path = folder / "resolved.yaml"
    if not path.exists() or not any(folder.glob("*.nc")):
        return
    before = yaml.safe_load(path.read_text(encoding="utf-8"))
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
    settings: dict[str, Any], run: dict[str, Any], days: tuple[str, str]
) -> Any:
    """The mapping method of a run.

    A run with `broad` first maps the sea level that is as wide as the basin, with the
    run of that name, and what follows sees the rest.

    It is a 4D-Var if the run has `physics`, DYMOST if it has `flow`, BFN-QG if it has
    `nudging`, wave packets if it has `packets`, and Gaussian scales otherwise.
    """
    from geobench.kb.backends.geostack.altimeter_maps import OptimalInterpolation
    from geobench.kb.backends.geostack.packet_maps import PacketInterpolation

    if "broad" in run:
        return _beside_broad(settings, run, days)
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
    return BesideBroad(
        broad=method_of(
            {**settings, "grid": box},
            broad,
            _widened(passes_span(settings, rest, days), 1),
        ),
        method=method_of(settings, rest, days),
        average=broad["average"] // run["average"],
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


@app.command
def maps(
    name: str,
    run: str,
    *,
    only: str | None = None,
    store: bool = False,
) -> None:
    """Make the daily maps of a run, one file per month or window.

    Args:
        name: The experiment.
        run: One of its runs.
        only: Only these months or windows, such as ``2017-01,2017-02``.
        store: Whether to copy each file to Azure when it is made.
    """
    from geobench.kb.backends.geostack.sea_level_qg import at_sea

    settings = experiment(name)
    chosen = settings["runs"][run]
    folder = MAPS / name / run
    folder.mkdir(parents=True, exist_ok=True)
    kept = {key: value for key, value in settings.items() if key != "starts"}
    # a run with QG starts from the maps of another, whose settings change it too
    names = [run, *(chosen[key] for key in ("around", "broad") if key in chosen)]
    resolved = {**kept, "runs": {each: settings["runs"][each] for each in names}}
    _check_settings(folder, resolved)
    manifest = {"git_commit": commit(), "experiment": name, "run": run}
    (folder / "manifest.json").write_text(json.dumps(manifest, indent=1))
    (folder / "resolved.yaml").write_text(yaml.safe_dump(resolved, sort_keys=False))
    wanted = None if only is None else only.split(",")
    for period, (start, end) in periods(settings).items():
        path = folder / f"{period}.nc"
        if path.exists() or (wanted is not None and period not in wanted):
            continue
        days = (str(start), str(end))
        passes = passes_of(settings, chosen, passes_span(settings, chosen, days))
        anomaly = method_of(settings, chosen, days)(passes)
        if (land := _land(settings, chosen)) is not None:
            anomaly = at_sea(anomaly, land)
        level = (anomaly + topography(settings, anomaly)).astype("float32")
        made = xr.Dataset({"ssh": level, "sla": anomaly.astype("float32")})
        # a run that is stopped while it writes leaves no half file behind
        partial = path.with_suffix(".partial")
        made.to_netcdf(partial, encoding={v: {"zlib": True} for v in made})
        os.replace(partial, path)
        logger.info(f"{name}/{run} {period}: {passes.sizes['points']} points")
        if store:
            store_folder(folder, f"{name}/runs/{run}")
        # compiled code holds the arrays of a 4D-Var window, about 0.5 GB of them
        jax.clear_caches()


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


def read_maps(name: str, run: str) -> xr.Dataset:
    """The maps of a run that are made so far."""
    paths = sorted((MAPS / name / run).glob("*.nc"))
    if not paths:
        raise FileNotFoundError(f"no maps of {run} yet: run `maps {name} {run}` first")
    return xr.concat([xr.load_dataset(path) for path in paths], "time").sortby("time")


def to_the_shore(level: xr.DataArray) -> xr.DataArray:
    """Maps that have no value on land, with that of the nearest sea there.

    A point between a cell of sea and one of land would otherwise not count.
    """
    if not level.isnull().any():
        return level
    return xr.concat([fill_land(day) for day in level], "time")


@app.command
def score(name: str, run: str, *, store: bool = False) -> None:
    """Score the maps of a run on the satellite that was left out.

    An experiment with windows gets a score for each, and their mean.

    Args:
        name: The experiment.
        run: One of its runs.
        store: Whether to copy the scores to Azure.
    """
    from geobench.kb.backends.geostack.published_maps import score_along_track

    settings = experiment(name)
    level = to_the_shore(read_maps(name, run)["ssh"])
    # a missing day would be interpolated from its neighbours, and score badly
    asked = sum(
        int((last - first) / np.timedelta64(1, "D")) + 1
        for first, last in periods(settings).values()
    )
    if level.sizes["time"] != asked:
        raise ValueError(
            f"{run} has {level.sizes['time']} of {asked} days: map the rest"
        )
    metrics = {"days": float(asked)}
    if "windows" in settings:
        parts = {key: days for key, days in periods(settings).items()}
        rows = {
            key: score_along_track(
                level.sel(time=slice(*days)),
                left_out(settings, days),
                settings["score"].get("spectrum"),
            )
            for key, days in parts.items()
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
    folder = MAPS / name / run
    record.write_metrics(folder / "scores.json", metrics)
    logger.info(f"{name}/{run}: {metrics}")
    if store:
        store_folder(folder, f"{name}/runs/{run}")


@app.command
def compare(name: str, first: str, second: str) -> None:
    """How much better the second run is than the first, day by day on the same points.

    Args:
        name: The experiment.
        first: One of its runs, such as the one without a change.
        second: Another, such as the one with it.
    """
    from geobench.kb.backends.geostack.published_maps import along_track_report

    settings = experiment(name)
    levels = [to_the_shore(read_maps(name, run)["ssh"]) for run in (first, second)]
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
    seen = read_passes(path, scored["level"], box=scored["box"], days=days)
    skipped = np.array(scored.get("skip", []), "datetime64[D]")
    kept = ~np.isin(seen["time"].values.astype("datetime64[D]"), skipped)
    return seen.isel(points=kept).rename(level="ssh")


if __name__ == "__main__":
    app()
