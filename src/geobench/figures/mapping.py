"""The four figures of a mapping method: its map beside the truth, that day's error, the
error over the whole period, and the spectral score over wavelength and period."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np
from jaxtyping import Float

from geobench.figures.compact import save_compact_png
from geobench.figures.interactive import colour_scale, write_figure


#: The score at which a scale stops being resolved.
LEVEL = 0.5


def mapping_figures(
    folder: str | Path,
    *,
    title: str,
    maps: Float[np.ndarray, "time lat lon"],
    truth: Float[np.ndarray, "time lat lon"],
    rmse: Float[np.ndarray, "lat lon"],
    score: Float[np.ndarray, "wavelength period"],
    longitudes: Float[np.ndarray, " lon"],
    latitudes: Float[np.ndarray, " lat"],
    dates: np.ndarray,
    wavelengths: Float[np.ndarray, " wavelength"],
    periods: Float[np.ndarray, " period"],
    resolved: tuple[float, float],
    day: int = 0,
) -> list[Path]:
    """Draw the four figures of a method, each as a compact PNG and an interactive HTML.

    The files are `maps`, `error`, `rmse` and `score`. The HTML holds the data, to the
    precision that `write_figure` states (the score as `float32`), and `read_figure`
    gives it back.

    Args:
        folder: Where the files go; it is made if it is missing.
        title: What made the maps.
        maps: The maps η̂ of sea level [m]; NaN on land.
        truth: The truth η on the same days and grid [m].
        rmse: The error of each cell over the whole period [m].
        score: S = 1 − PSD(η̂ − η) / PSD(η). It is drawn from 0 to 1, and a value below 0
            is clipped in the colours only.
        longitudes: The evenly spaced centres of the cells [degrees].
        latitudes: The evenly spaced centres of the cells [degrees].
        dates: The days, as `datetime64`.
        wavelengths: The wavelengths of the score [degrees].
        periods: Its periods [days].
        resolved: The shortest wavelength [degrees] and period [days] that the maps
            resolve, NaN where the score does not cross 0.5.
        day: The index of the day that is drawn.

    Returns:
        The four PNGs, and then the four HTML files.

    Raises:
        ValueError: If the shapes do not agree, a wavelength or period is not a
            positive number, or the day has no cell with both a map and a truth.
    """
    _check(maps, truth, rmse, score, longitudes, latitudes, dates, wavelengths, periods)
    if not np.isfinite(maps[day] - truth[day]).any():
        raise ValueError(f"the maps and the truth share no cell on day {day}.")
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)

    # --- the axes increase, as the figures need them ---
    east, north = np.argsort(longitudes), np.argsort(latitudes)
    longitudes, latitudes = longitudes[east], latitudes[north]
    drawn, true, spread = (
        field[np.ix_(north, east)] for field in (maps[day], truth[day], rmse)
    )
    error = drawn - true
    when = str(np.datetime64(dates[day], "D"))
    period = f"{np.datetime64(dates[0], 'D')} to {np.datetime64(dates[-1], 'D')}"

    # --- three figures of maps ---
    low, high = np.nanpercentile([drawn, true], [0.5, 99.5])
    level = colour_scale("viridis", low, high, "sea level (m)")
    # a map equal to the truth still needs a scale with two ends
    reach = float(np.nanpercentile(np.abs(error), 99.5)) or 1e-3
    signed = colour_scale("RdBu_r", -reach, reach, "map − truth (m)")
    most = float(np.nanpercentile(spread, 99.5)) or 1e-3
    size = colour_scale("Purples", 0.0, most, "RMSE (m)", "max")
    figures = {
        "maps": [("Map", when, level, drawn), ("Truth", when, level, true)],
        "error": [
            (
                "Error of the map",
                f"{when}, typical error (RMSE) {_rms(error):.3f} m",
                signed,
                error,
            )
        ],
        "rmse": [("Error of each cell over the period", period, size, spread)],
    }
    notes = {
        "maps": "Both panels have the same colours.",
        "error": "Red where the map is too high, blue where it is too low.",
        "rmse": "The root mean square, over the days, of the map minus the truth.",
    }
    for name, panels in figures.items():
        _draw_maps(folder / name, title, notes[name], panels, longitudes, latitudes)

    # --- and the score ---
    across, up = np.argsort(wavelengths), np.argsort(periods)
    _draw_score(
        folder / "score",
        title,
        score[np.ix_(across, up)].T,
        wavelengths[across],
        periods[up],
        resolved,
    )
    names = [*figures, "score"]
    return [folder / f"{name}.{kind}" for kind in ("png", "html") for name in names]


def _check(
    maps: np.ndarray,
    truth: np.ndarray,
    rmse: np.ndarray,
    score: np.ndarray,
    longitudes: np.ndarray,
    latitudes: np.ndarray,
    dates: np.ndarray,
    wavelengths: np.ndarray,
    periods: np.ndarray,
) -> None:
    grid = (latitudes.size, longitudes.size)
    expected = {
        "maps": (maps, (len(dates), *grid)),
        "truth": (truth, (len(dates), *grid)),
        "rmse": (rmse, grid),
        "score": (score, (wavelengths.size, periods.size)),
    }
    for name, (array, shape) in expected.items():
        if array.shape != shape:
            raise ValueError(f"{name} has the shape {array.shape}, and not {shape}.")
    for name, scales in (("wavelengths", wavelengths), ("periods", periods)):
        if not (np.isfinite(scales) & (scales > 0)).all():
            raise ValueError(f"{name} must be positive: leave the mean out.")


def _rms(values: np.ndarray) -> float:
    return float(np.sqrt(np.nanmean(values**2)))


def _ends(centres: Float[np.ndarray, " cell"]) -> tuple[float, float]:
    """The outer edges of the first and the last cell."""
    first, last = 0.5 * np.diff(centres)[[0, -1]]
    return float(centres[0] - first), float(centres[-1] + last)


def _draw_maps(
    path: Path,
    title: str,
    note: str,
    panels: Sequence[tuple[str, str, dict[str, Any], np.ndarray]],
    longitudes: np.ndarray,
    latitudes: np.ndarray,
) -> None:
    """The panels of (title, line, scale, field), side by side."""
    from matplotlib.figure import Figure

    box = [*_ends(longitudes), *_ends(latitudes)]
    aspect = 1.0 / np.cos(np.deg2rad(latitudes.mean()))

    # --- PNG ---
    tall = aspect * (box[3] - box[2]) / (box[1] - box[0])
    figure = Figure(figsize=(4.4 * len(panels), 3.8 * tall + 1.7), layout="constrained")
    figure.suptitle(title)
    axes = figure.subplots(1, len(panels), squeeze=False)[0]
    for axis, (name, line, scale, field) in zip(axes, panels, strict=True):
        image = axis.imshow(
            field, origin="lower", extent=box, aspect=aspect, **_colours(scale)
        )
        axis.set_title(f"{name}\n{line}", fontsize=10, loc="left")
        axis.set_xlabel("longitude (°)")
        axis.set_ylabel("latitude (°)")
        figure.colorbar(
            image,
            ax=axis,
            label=scale["unit"],
            extend=scale["extend"],
            orientation="horizontal",
        )
    save_compact_png(figure, path.with_suffix(".png"), dpi=130)

    # --- HTML ---
    centres = {"x": longitudes[[0, -1]], "y": latitudes[[0, -1]]}
    write_figure(
        path.with_suffix(".html"),
        title,
        note,
        "maps",
        [
            {
                "title": name,
                "line": line,
                "scale": scale,
                "layers": [
                    {"kind": "field", "values": field, "name": "m", **centres},
                ],
            }
            for name, line, scale, field in panels
        ],
        box=box,
        aspect=float(aspect),
        axes="lonlat",
        columns=len(panels),
    )


def _colours(scale: dict[str, Any]) -> dict[str, Any]:
    """The colours of a `colour_scale`, for matplotlib."""
    from matplotlib.colors import LinearSegmentedColormap

    colours = LinearSegmentedColormap.from_list("scale", scale["steps"])
    return {"cmap": colours, "vmin": scale["low"], "vmax": scale["high"]}


def _draw_score(
    path: Path,
    title: str,
    score: Float[np.ndarray, "period wavelength"],
    wavelengths: np.ndarray,
    periods: np.ndarray,
    resolved: tuple[float, float],
) -> None:
    from matplotlib.figure import Figure
    from matplotlib.ticker import LogLocator, NullFormatter, ScalarFormatter

    scale = colour_scale("Blues", 0.0, 1.0, "spectral score", "min")
    names = ["wavelength (°)", "period (days)"]
    contour = _contour(score, wavelengths, periods)
    x, y = np.log10(wavelengths), np.log10(periods)
    box = [*_ends(x), *_ends(y)]
    shortest, soonest = resolved
    found = [
        f"{what} {value:.3g}{unit}"
        for what, value, unit in (
            ("wavelength", shortest, "°"),
            ("period", soonest, " days"),
        )
        if np.isfinite(value)
    ]
    line = f"Shortest resolved: {', '.join(found)}" if found else "No resolved scale"
    note = (
        f"1 is perfect. The line is the score of {LEVEL}, where half of the energy is "
        "error. The dashed lines are the shortest wavelength and period resolved, "
        "which leave out patches cut off from the largest scales."
    )
    if len(found) < 2:
        note += f" A scale without a line: the contour of {LEVEL} was not crossed."

    # the two scales, as lines across the whole figure
    marks: list[dict[str, Any]] = [
        {"x": np.log10([a, b]), "y": np.log10([c, d]), "name": name}
        for a, b, c, d, name, value in (
            (shortest, shortest, 10 ** box[2], 10 ** box[3], names[0], shortest),
            (10 ** box[0], 10 ** box[1], soonest, soonest, names[1], soonest),
        )
        if np.isfinite(value)
    ]

    # --- PNG ---
    figure = Figure(figsize=(6.2, 5.2), layout="constrained")
    figure.suptitle(title)
    axis = figure.subplots()
    image = axis.pcolormesh(
        10 ** _edges(x), 10 ** _edges(y), score, **_colours(scale), rasterized=True
    )
    axis.plot(contour[:, 0], contour[:, 1], color="black", lw=1.8)
    for mark in marks:
        axis.plot(10 ** mark["x"], 10 ** mark["y"], "--", color="#f47230", lw=1.5)
    axis.set(xscale="log", yscale="log", xlabel=names[0], ylabel=names[1])
    axis.set(xlim=10 ** np.array(box[:2]), ylim=10 ** np.array(box[2:]))
    for one in (axis.xaxis, axis.yaxis):
        one.set_major_locator(LogLocator(subs=(1.0, 2.0, 5.0)))
        one.set_major_formatter(ScalarFormatter())
        one.set_minor_formatter(NullFormatter())
    axis.set_title(f"Spectral score\n{line}", fontsize=10, loc="left")
    figure.colorbar(image, ax=axis, label=scale["unit"], extend=scale["extend"])
    save_compact_png(figure, path.with_suffix(".png"), dpi=130)

    # --- HTML ---
    # kept exactly: a score of −1,000 at small, fast scales leaves few steps to 0 to 1
    layers: list[dict[str, Any]] = [
        {
            "kind": "field",
            "exact": True,
            "values": score,
            "x": x,
            "y": y,
            "name": "score",
        }
    ]
    if len(contour):
        places = np.log10(contour)
        layers.append(
            {"kind": "lines", "x": places[:, 0], "y": places[:, 1], "name": "contour"}
        )
    layers += [{"kind": "lines", "dashed": True, **mark} for mark in marks]
    write_figure(
        path.with_suffix(".html"),
        title,
        note,
        "maps",
        [{"title": "Spectral score", "line": line, "scale": scale, "layers": layers}],
        box=box,
        # three quarters as high as it is wide
        aspect=0.75 * (box[1] - box[0]) / (box[3] - box[2]),
        axes="log",
        names=names,
        columns=1,
    )


def _edges(centres: Float[np.ndarray, " cell"]) -> Float[np.ndarray, " cell+1"]:
    """The edges of cells: halfway between their centres."""
    first, last = _ends(centres)
    return np.concatenate([[first], 0.5 * (centres[:-1] + centres[1:]), [last]])


def _contour(
    score: Float[np.ndarray, "period wavelength"],
    wavelengths: np.ndarray,
    periods: np.ndarray,
) -> Float[np.ndarray, "point 2"]:
    """The lines where the score is 0.5, as (wavelength, period), split by NaN rows.

    They are found in frequency, where the score's cells are evenly spaced and where the
    mapping challenges read the resolved scales. Every patch has its line, also one cut
    off from the largest scales, which the resolved scales leave out.
    """
    from matplotlib.figure import Figure

    known = score[np.isfinite(score)]
    if not known.size or not known.min() < LEVEL < known.max():
        return np.empty((0, 2))
    axis = Figure().subplots()
    lines = axis.contour(1.0 / wavelengths, 1.0 / periods, score, levels=[LEVEL])
    split = [
        row for line in lines.allsegs[0] if len(line) for row in (line, [[np.nan] * 2])
    ]
    return 1.0 / np.concatenate([np.empty((0, 2)), *split])
