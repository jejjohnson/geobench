"""Draw the maps of ``map_altimeters.py`` beside published ones, as figures and a video.

pixi run -e mapping python scripts/draw_maps.py figures gulf_stream_2017 plain
pixi run -e mapping python scripts/draw_maps.py video gulf_stream_2017 plain
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import cyclopts
import matplotlib
import numpy as np
import xarray as xr
from loguru import logger
from map_altimeters import (
    MAPS,
    RAW,
    experiment,
    left_out,
    passes_of,
    read_maps,
    scored_level,
)

from geobench.core import record
from geobench.core.store import store_folder
from geobench.figures import altimeters as draw
from geobench.figures.compact import save_compact_png
from geobench.kb.backends.geostack.published_maps import along_track_report, scores_of
from geobench.kb.backends.geostack.sea_level_qg import at_sea, to_the_shore


matplotlib.use("Agg")

import matplotlib.pyplot as plt


app = cyclopts.App(help="Draw sea level maps beside published ones.")


def every_map(
    settings: dict[str, Any], name: str, runs: list[str], *, scored: bool = False
) -> dict[str, Any]:
    """Sea level [m] on (time, lat, lon) of each set of maps, by its label.

    With ``scored``, it is the level that the judge of the experiment sees, which may be
    an anomaly. A published file may hold more days and a wider area than ours, and is
    cut to them.
    """

    def field(maps: xr.Dataset) -> xr.DataArray:
        return scored_level(settings, maps) if scored else maps["ssh"]

    found = {}
    cut = {axis: slice(*settings["grid"][axis][:2]) for axis in ("lat", "lon")}
    if "days" in settings:
        cut["time"] = slice(*settings["days"])
    for label, file in settings.get("published", {}).items():
        level = field(xr.load_dataset(RAW / settings["record"] / file))
        level = level.assign_coords(lon=level["lon"] % 360.0)
        found[label] = level.sortby(["time", "lat", "lon"]).sel(cut)
    for run in runs:
        found[settings["labels"][run]] = field(read_maps(MAPS / name / run))
    return {key: level.transpose("time", "lat", "lon") for key, level in found.items()}


def reference_of(settings: dict[str, Any]) -> list[str]:
    """The published maps that ours stand beside, the first of the experiment."""
    return list(settings.get("published", {}))[:1]


def colours_of(settings: dict[str, Any], labels: list[str]) -> dict[str, str]:
    """A colour for each label, the same in every figure."""
    order = [*reference_of(settings), *settings["labels"].values()]
    order += [label for label in settings.get("published", {}) if label not in order]
    return {label: draw.SERIES[order.index(label)] for label in labels}


@app.command
def figures(name: str, *runs: str, day: str | None = None, store: bool = False) -> None:
    """Write the table of scores and four figures, each PNG with the arrays it shows.

    Args:
        name: The experiment.
        runs: Its runs to draw.
        day: The day of the maps, or that of the experiment's `drawn`.
        store: Whether to copy the figures to Azure.
    """
    settings = experiment(name)
    folder = MAPS / name / "figures" / "-".join(runs)
    folder.mkdir(parents=True, exist_ok=True)
    maps = every_map(settings, name, list(runs))
    colours = colours_of(settings, list(maps))
    day = str(settings["drawn"]["day"]) if day is None else day
    track, spectrum = left_out(settings), settings["score"].get("spectrum")
    reports = {
        key: along_track_report(to_the_shore(level), track, spectrum)
        for key, level in every_map(settings, name, list(runs), scored=True).items()
    }
    metrics = {
        f"{key}.{quantity}": value
        for key, report in reports.items()
        for quantity, value in scores_of(report).items()
    }
    record.write_metrics(folder / "scores.json", metrics)
    for key, report in reports.items():
        row = scores_of(report)
        logger.info(
            f"{key}: mu {row['mu']:.3f}, {row['wavelength']:.0f} km, "
            f"{100 * row['rmse']:.2f} cm"
        )

    # ours and the first published maps; the table has them all
    drawn = [*reference_of(settings), *(settings["labels"][run] for run in runs)]
    shown = {key: maps[key] for key in drawn}
    if "land" in settings["drawn"]:
        land = xr.load_dataarray(settings["drawn"]["land"])
        shown = {key: at_sea(level, land) for key, level in shown.items()}
    with plt.rc_context(draw.STYLE):
        _maps(folder, settings, runs[-1], shown, track, day)
        _resolution(folder, settings, reports, colours)
        _pass(folder, settings, {key: reports[key] for key in drawn}, colours, day)
        _error(folder, settings, {key: reports[key] for key in drawn})
    if store:
        store_folder(folder, f"{name}/figures/{folder.name}")


def _save(figure: Any, folder: Path, stem: str, **arrays: np.ndarray) -> None:
    path = folder / f"{stem}.png"
    save_compact_png(figure, path, dpi=170, bbox_inches="tight")
    np.savez_compressed(folder / f"{stem}.npz", **arrays)
    plt.close(figure)


def _maps(folder, settings, run, maps, track, day) -> None:
    # one day of each map, with the passes that made ours, and those that score it
    figure, panels = plt.subplots(
        1,
        len(maps),
        figsize=(3.9 * len(maps) + 0.8, 4.5),
        layout="constrained",
        sharey=True,
    )
    judge = settings["drawn"]["judge"]
    before, after = (str(np.datetime64(day) + np.timedelta64(k, "D")) for k in (-3, 3))
    used = passes_of(settings, settings["runs"][run], (before, after))
    seen = track.sel(points=np.abs(track.time.values - np.datetime64(day)) < 3 * DAY)
    arrays = {}
    for index, (axes, (key, level)) in enumerate(
        zip(panels, maps.items(), strict=True)
    ):
        one = level.sel(time=day)
        lon, lat = one["lon"].values, one["lat"].values
        limits, contour = settings["drawn"]["level"], settings["drawn"]["contour"]
        image = draw.draw_level(axes, lon, lat, one.values, limits, key, contour)
        ours = index > 0 or not reference_of(settings)
        if ours:
            axes.scatter(used["lon"], used["lat"], s=3, c="white", lw=0, alpha=0.8)
        else:
            axes.scatter(seen["lon"], seen["lat"], s=2, c=draw.INK, lw=0)
        note = "white: tracks used" if ours else f"black: {judge}, for the score"
        axes.text(
            0.02,
            0.02,
            f"{note}, ±3 days",
            transform=axes.transAxes,
            fontsize=8,
            bbox={"fc": "#bbbbbb" if ours else "white", "ec": "none", "alpha": 0.9},
        )
        arrays |= {f"map_{index}": one.values, f"lon_{index}": lon, f"lat_{index}": lat}
    figure.colorbar(image, ax=panels, shrink=0.8, label="sea level (m)")
    figure.suptitle(f"{settings['drawn']['name']} sea level, {day}", x=0.01, ha="left")
    _save(figure, folder, "maps", labels=np.array(list(maps)), **arrays)


DAY = np.timedelta64(86400, "s")


def _resolution(folder, settings, reports, colours) -> None:
    curves = {
        key: (
            1.0 / report["wavenumber"].values,
            report["psd_score"].values,
            float(report["lambda_x"]),
        )
        for key, report in reports.items()
    }
    figure, axes = plt.subplots(figsize=(7, 4.4), layout="constrained")
    draw.draw_resolution(axes, curves, colours)
    axes.set_title(f"Scales resolved along {settings['drawn']['judge']}")
    arrays = {f"score_{i}": curve[1] for i, curve in enumerate(curves.values())}
    wavelength = next(iter(curves.values()))[0]
    labels = np.array(list(curves))
    _save(figure, folder, "resolution", wavelength=wavelength, labels=labels, **arrays)


def _pass(folder, settings, reports, colours, day) -> None:
    # the longest pass within two days of the day
    first = next(iter(reports.values()))
    time = first["time"].values
    near = np.flatnonzero(np.abs(time - np.datetime64(day)) < 2 * DAY)
    cuts = np.flatnonzero(np.diff(time[near]) > np.timedelta64(60, "s")) + 1
    longest = max(np.split(near, cuts), key=len)
    lat = first["lat"].values[longest]
    figure, axes = plt.subplots(figsize=(7, 4), layout="constrained")
    seen = first["seen"].values[longest]
    axes.plot(
        lat, seen, color="#9a9a9a", lw=1, label=f"{settings['drawn']['judge']} measured"
    )
    arrays = {"lat": lat, "seen": seen}
    for index, (key, report) in enumerate(reports.items()):
        sampled = report["sampled"].values[longest]
        axes.plot(lat, sampled, color=colours[key], lw=2, label=key)
        arrays[f"map_{index}"] = sampled
    when = np.datetime_as_string(time[longest[0]], unit="m").replace("T", " ")
    where = draw.longitude(float(first["lon"].values[longest].mean()))
    judge = settings["drawn"]["judge"]
    axes.set_title(f"One {judge} pass near {where}, {when} UTC")
    axes.set(xlabel="latitude (°N)", ylabel="sea level (m)")
    axes.grid(color=draw.GRID, lw=0.6)
    axes.legend(frameon=False)
    _save(figure, folder, "one_pass", labels=np.array(list(reports)), **arrays)


def _error(folder, settings, reports) -> None:
    # the typical error in cells of one degree
    figure, panels = plt.subplots(
        1,
        len(reports),
        figsize=(3.9 * len(reports) + 0.8, 4.5),
        layout="constrained",
        sharey=True,
    )
    lon, lat = (
        np.arange(settings["grid"][axis][0], settings["grid"][axis][1] + 0.1)
        for axis in ("lon", "lat")
    )
    arrays, top = {"lon": lon, "lat": lat}, settings["drawn"]["error"]
    for index, (axes, (key, report)) in enumerate(
        zip(panels, reports.items(), strict=True)
    ):
        error = report["sampled"].values - report["seen"].values
        known = np.isfinite(error)
        where = (report["lat"].values[known], report["lon"].values[known])
        square, _, _ = np.histogram2d(*where, (lat, lon), weights=error[known] ** 2)
        count, _, _ = np.histogram2d(*where, (lat, lon))
        spread = 100 * np.sqrt(square / count)
        image = axes.pcolormesh(lon, lat, spread, cmap="Blues", vmin=0, vmax=top)
        axes.set_title(f"{key}\n{100 * np.sqrt(np.mean(error[known] ** 2)):.1f} cm")
        axes.set_aspect(1.0 / np.cos(np.radians(np.mean(lat))))
        axes.xaxis.set_major_formatter(draw.longitude)
        axes.yaxis.set_major_formatter(draw.latitude)
        arrays[f"rmse_{index}"] = spread
    figure.colorbar(image, ax=panels, shrink=0.8, label="typical error (cm)")
    _save(figure, folder, "error", labels=np.array(list(reports)), **arrays)


@app.command
def video(name: str, *runs: str, store: bool = False) -> None:
    """Write a video of the days: published maps, and each run with its passes.

    Args:
        name: The experiment.
        runs: Its runs to draw.
        store: Whether to copy the video to Azure.
    """
    settings = experiment(name)
    folder = MAPS / name / "figures" / "-".join(runs)
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / "days.mp4"
    maps = every_map(settings, name, list(runs))
    maps = {
        k: maps[k]
        for k in [*reference_of(settings), *(settings["labels"][r] for r in runs)]
    }
    colours = colours_of(settings, list(maps))
    track = left_out(settings)
    spectrum = settings["score"].get("spectrum")
    scores = {
        key: along_track_report(to_the_shore(level), track, spectrum)
        for key, level in every_map(settings, name, list(runs), scored=True).items()
        if key in maps
    }
    dates = np.unique(np.concatenate([level["time"].values for level in maps.values()]))
    for key, level in maps.items():
        if level.sizes["time"] != dates.size:
            raise ValueError(f"{key} has {level.sizes['time']} of {dates.size} days")
    first, last = (str(date)[:10] for date in dates[[0, -1]])
    used = passes_of(settings, settings["runs"][runs[-1]], (first, last))

    with plt.rc_context(draw.STYLE):
        figure = plt.figure(figsize=(6.4 * len(maps), 8.4), dpi=100)
        grid = figure.add_gridspec(
            2,
            len(maps),
            height_ratios=[4, 1],
            hspace=0.25,
            wspace=0.12,
            left=0.06,
            right=0.9,
            top=0.92,
            bottom=0.07,
        )
        images, dots = [], []
        low, high = settings["drawn"]["level"]
        for index, (key, level) in enumerate(maps.items()):
            axes = figure.add_subplot(grid[0, index])
            lon, lat = level["lon"].values, level["lat"].values
            # the cells reach half a step past the outer centres
            half = (lon[1] - lon[0]) / 2
            image = axes.imshow(
                level.values[0],
                origin="lower",
                cmap="viridis",
                vmin=low,
                vmax=high,
                interpolation="bilinear",
                extent=(lon[0] - half, lon[-1] + half, lat[0] - half, lat[-1] + half),
                aspect=1.0 / np.cos(np.radians(np.mean(lat))),
            )
            axes.set_title(key, fontsize=14)
            axes.set(xlim=lon[[0, -1]], ylim=lat[[0, -1]])
            axes.xaxis.set_major_formatter(draw.longitude)
            axes.yaxis.set_major_formatter(draw.latitude)
            images.append((image, level.values))
            ours = index > 0 or not reference_of(settings)
        if ours:
            dots.append(axes.scatter([], [], s=5, c="white", lw=0))
        bar = figure.add_axes((0.92, 0.36, 0.012, 0.48))
        figure.colorbar(image, cax=bar, label="sea level (m)")
        axes = figure.add_subplot(grid[1, :])
        for key, report in scores.items():
            weekly = (
                report["score_t"].rolling(day=15, center=True, min_periods=5).mean()
            )
            axes.plot(report["day"], weekly, color=colours[key], lw=2, label=key)
        axes.set(ylabel="μ, 15-day mean", xlim=(dates[0], dates[-1]))
        axes.grid(color=draw.GRID, lw=0.6)
        axes.legend(
            frameon=False, ncols=len(scores), loc="lower left", bbox_to_anchor=(0, 0.98)
        )
        line = axes.axvline(dates[0], color=draw.INK, lw=1.2)
        title = figure.text(0.06, 0.965, "", fontsize=15, weight="bold")

        def show(frame: int) -> None:
            for image, values in images:
                image.set_data(values[frame])
            near = np.abs(used["time"].values - dates[frame] - DAY // 2) <= DAY // 2
            places = np.stack([used["lon"].values, used["lat"].values], -1)[near]
            for each in dots:
                each.set_offsets(places)
            line.set_xdata([dates[frame], dates[frame]])
            title.set_text(f"{str(dates[frame])[:10]}, white: the tracks of that day")

        draw.write_video(path, range(len(dates)), show, figure)
    logger.info(f"{path}: {path.stat().st_size / 1e6:.1f} MB")
    if store:
        store_folder(folder, f"{name}/figures/{folder.name}")


if __name__ == "__main__":
    app()
