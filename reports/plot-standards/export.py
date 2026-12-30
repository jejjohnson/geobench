"""Rebuild docs/apps/plots/data/ from the plot standards kit: one function per plot.

    python export.py --kit plot-standards            # every plot
    python export.py --kit plot-standards ssh-map    # one

Only a few shares and periods for the text are computed anew here. Each function runs the
kit's own recipe (the one that draws the static plot) and keeps the arrays that the recipe
hands to its base functions, or reads them back from the finished figure. So a page plot cannot drift away from its static twin.

Each plot becomes one JSON file. Short curves are plain lists. Large arrays are whole numbers
of a small step, as differences between neighbours, deflated and base64 (see `pack`).
"""

from __future__ import annotations

import argparse
import base64
import inspect
import json
import sys
import warnings
import zlib
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

SITE = Path(__file__).resolve().parents[2] / "docs" / "apps" / "plots" / "data"
PLOTS = {}


def plot(name):
    """Register an export under its plot's name."""
    return lambda function: PLOTS.setdefault(name, function)


# --- shared by all plots ---


def handed_over(name, *functions):
    """Run one recipe, and return what it handed to each base function, and its figure.

    `functions` are pairs of a module and a name, such as `(maps, "height_map")`. Each gives a
    list of calls, and a call is a dict of its arguments by name.
    """
    calls = {function: [] for _, function in functions}
    kept = {
        (module, function): getattr(module, function) for module, function in functions
    }

    def watch(module, function):
        original = kept[module, function]

        def watched(*args, **settings):
            bound = inspect.signature(original).bind(*args, **settings)
            bound.apply_defaults()
            calls[function].append(dict(bound.arguments))
            return original(*args, **settings)

        return watched

    for module, function in functions:
        setattr(module, function, watch(module, function))
    try:
        figure = figures.RECIPES[name]()
        figure.canvas.draw()
    finally:
        for (module, function), original in kept.items():
            setattr(module, function, original)
    return calls, figure


def pack(values, step, along):
    """An array as whole numbers of `step`, small once they are differences `along` some axes.

    `along` counts how often to take differences along each axis. 0 stands for a missing value.
    The page undoes this in `unpack` of engine.js; every value is right to half a step.
    """
    values = np.asarray(values, float)
    low = np.floor(np.nanmin(values) / step) * step
    known = np.isfinite(values)
    whole = np.where(
        known, np.round((np.where(known, values, low) - low) / step) + 1, 0
    )
    if whole.max() > 65535:
        raise ValueError("the step is too small for 16 bits")
    whole = whole.astype(np.int64)
    for axis, times in enumerate(along):
        for _ in range(times):
            whole = np.diff(whole, axis=axis, prepend=0)
    whole = (whole + 32768) % 65536 - 32768  # the page adds up modulo 2^16
    whole = np.where(whole < 0, -2 * whole - 1, 2 * whole).astype(np.uint16)
    raw = (whole & 255).astype(np.uint8).tobytes() + (whole >> 8).astype(
        np.uint8
    ).tobytes()
    deflate = zlib.compressobj(9, zlib.DEFLATED, -15, 9)
    return {
        "shape": values.shape,
        "step": step,
        "low": round(float(low), 10),
        "along": along,
        "packed": base64.b64encode(deflate.compress(raw) + deflate.flush()).decode(),
    }


def short(values, digits=5):
    """A plain list with this many digits, `null` for missing."""
    return [
        None if not np.isfinite(v) else float(f"{v:.{digits}g}")
        for v in np.ravel(values)
    ]


def days(times):
    """Dates as whole days since 1970."""
    return np.asarray(times, "M8[D]").astype(int).tolist()


def axis_grid(values):
    """A regular axis as its first and last value."""
    return [round(float(values[0]), 6), round(float(values[-1]), 6)]


def colours_of(mappable, variable=None):
    """The colour scale of an image in a finished figure: its limits, and 256 colours."""
    from matplotlib.colors import to_hex

    low, high = mappable.get_clim()
    scale = {
        "low": low,
        "high": high,
        "colours": [to_hex(c)[1:] for c in mappable.cmap(np.linspace(0, 1, 256))],
    }
    if variable:
        scale |= {"title": VARIABLES[variable].label, "unit": VARIABLES[variable].unit}
    scale["extend"] = "max" if low == 0 else "both"
    return scale


def steps_of(contours):
    """The levels and flat colours of filled contours in a finished figure."""
    from matplotlib.colors import to_hex

    return {
        "levels": short(contours.levels),
        "colours": [to_hex(c)[1:] for c in contours.get_facecolor()],
        "extend": contours.extend,
    }


def thin(ring, least):
    """The corners of an outline without those closer than `least` to the last one kept."""
    kept = [ring[0]]
    for corner in ring[1:]:
        if np.abs(corner - kept[-1]).max() >= least:
            kept.append(corner)
    return kept


def land_of(ax, least=0.1):
    """The coasts that the kit drew on a map, as a list of `[x, y, x, y, …]`."""
    rings = [thin(patch.get_xy(), least) for patch in ax.patches]
    return [np.round(ring, 2).ravel().tolist() for ring in rings if len(ring) > 3]


def scale_with_centre(mappable, title, unit):
    """The colours of a two-sided scale whose white is not in the middle of its values."""
    from matplotlib.colors import to_hex

    norm = mappable.norm
    return {
        "low": norm.vmin, "centre": norm.vcenter, "high": norm.vmax,
        "colours": [to_hex(c)[1:] for c in mappable.cmap(np.linspace(0, 1, 256))],
        "title": title, "unit": unit, "extend": "neither",
    }  # fmt: skip


def log_scale(mappable, title, unit, extend):
    """The colours of a logarithmic scale."""
    low, high = mappable.get_clim()
    return colours_of(mappable) | {
        "low": low,
        "high": high,
        "log": True,
        "title": title,
        "unit": unit,
        "extend": extend,
    }


# Each set of satellites keeps one colour on the whole page.
SATELLITES = {
    "1 altimeter": "#d95f02",
    "4 altimeters": "#b0227f",
    "1 wide swath (SWOT)": "#1b6fb8",
}


# --- the plots ---


@plot("ssh-map")
def ssh_map():
    calls, figure = handed_over("ssh-map", (maps, "height_map"), (maps, "add_contours"))
    drawn = calls["height_map"][0]
    year = data.ssh_maps("NeurOST")
    first = int(np.flatnonzero(year.time.values == np.datetime64(figures.DAY))[0])
    weekly = np.arange(first % 7, year.sizes["time"], 7)
    day = {
        "lon": axis_grid(drawn["lon"]),
        "lat": axis_grid(drawn["lat"]),
        "scale": colours_of(figure.axes[0].images[0], "ssh"),
        "contour_step": calls["add_contours"][0]["step"],
        "first": first // 7,
        "days": days(year.time.values[weekly]),
        "ssh": pack(drawn["ssh"], 1e-4, (1, 2)),
    }
    # the other weeks go into a second file, which the page reads after the first drawing
    yield "ssh-map", day
    yield "ssh-map-year", {"ssh": pack(year.values[weekly], 2.5e-3, (0, 1, 2))}


@plot("currents")
def currents():
    calls, figure = handed_over("currents", (maps, "current_map"), (maps, "add_arrows"))
    drawn, arrows = calls["current_map"][0], calls["add_arrows"][0]
    ax = figure.axes[0]
    inches = ax.get_window_extent().width / figure.dpi
    yield (
        "currents",
        {
            "lon": axis_grid(drawn["lon"]),
            "lat": axis_grid(drawn["lat"]),
            "scale": colours_of(ax.images[0], "speed"),
            "every": arrows["every"],
            "reference": arrows["reference"],
            # one metre per second, as a share of the width of the map
            "arrow": round(1 / 6 / inches, 5),
            "speed": pack(np.hypot(drawn["east"], drawn["north"]), 1e-3, (1, 1)),
            "east": pack(drawn["east"], 2e-3, (1, 1)),
            "north": pack(drawn["north"], 2e-3, (1, 1)),
        },
    )


@plot("gappy-series")
def gappy_series():
    calls, figure = handed_over("gappy-series", (series, "gappy_series"))
    drawn, ax = calls["gappy_series"][0], figure.axes[0]
    daily, mean = (line.get_ydata() for line in ax.lines[:2])
    spans = [(p.get_x(), p.get_x() + p.get_width()) for p in ax.patches]
    yield (
        "gappy-series",
        {
            "label": drawn["label"],
            "smooth_days": drawn["smooth_days"],
            "start": days(drawn["time"][:1])[0],
            "daily": pack(daily, 0.01, (1,)),
            "mean": pack(mean, 0.01, (2,)),
            "gaps": [[round(a), round(b)] for a, b in spans],
            "missing": int(np.isnan(daily).sum()),
            "ylim": short(ax.get_ylim()),
        },
    )


@plot("hovmoller")
def hovmoller():
    calls, figure = handed_over(
        "hovmoller", (series, "hovmoller"), (series, "add_speed_line")
    )
    drawn, line = calls["hovmoller"][0], calls["add_speed_line"][0]
    yield (
        "hovmoller",
        {
            "lon": axis_grid(drawn["lon"]),
            "days": days(drawn["time"][[0, -1]]),
            "scale": colours_of(figure.axes[0].collections[0], drawn["variable"]),
            "line": {
                "lon": line["x"],
                "start": days([line["start"]])[0],
                "speed": line["speed"],
                "days": line["days"],
                "km_per_degree": line["km_per_x"],
            },
            "field": pack(drawn["field"], 5e-4, (1, 1)),
        },
    )


@plot("wavenumber-spectrum")
def wavenumber_spectrum():
    calls, figure = handed_over(
        "wavenumber-spectrum",
        (spectra, "spectrum_lines"),
        (spectra, "scale_axis"),
        (spectra, "add_slope"),
    )
    drawn, ax = calls["spectrum_lines"][0], figure.axes[0]
    yield (
        "wavenumber-spectrum",
        {
            "label": drawn["label"],
            "xlim": short(ax.get_xlim()),
            "ylim": short(ax.get_ylim()),
            "wavelengths": calls["scale_axis"][0]["ticks"],
            "maps": {
                name: {"k": short(k), "power": short(p)}
                for name, (k, p) in drawn["spectra"].items()
            },
            "slopes": [
                {
                    "name": str(s["label"] or s["slope"]),
                    "k": short([s["start"], s["end"]]),
                    "power": short(line.get_ydata()),
                }
                for s, line in zip(
                    calls["add_slope"], ax.lines[len(drawn["spectra"]) :]
                )
            ],
        },
    )


@plot("space-time-score")
def space_time_score():
    calls, figure = handed_over("space-time-score", (spacetime, "score_limits"))
    drawn, top = calls["score_limits"][0], figure.axes[0]
    k, f = drawn["k"], drawn["f"]
    # what the axes show, and one row or column more
    shown_k = slice(0, int(np.sum(1 / k >= top.get_xlim()[1])) + 1)
    shown_f = slice(0, int(np.sum(1 / f >= top.get_ylim()[1])) + 1)
    cut = (shown_f, shown_k)
    yield (
        "space-time-score",
        {
            "wavelength": short(1 / k[shown_k][[0, -1]], 8),
            "period": short(1 / f[shown_f][[0, -1]], 8),
            "xlim": short(top.get_xlim()),
            "ylim": short(top.get_ylim()),
            "power": pack(np.log10(drawn["power"][cut]), 1e-3, (1, 1)),
            "power_steps": steps_of(top.collections[0]),
            "score_steps": steps_of(figure.axes[1].collections[0]),
            "maps": [
                {
                    "name": name,
                    "colour": drawn["colours"][name],
                    "resolved": short(spacetime.resolved(k, f, score), 8),
                    # scores far below zero are all drawn alike
                    "score": pack(np.maximum(score[cut], -5), 1e-3, (1, 1)),
                }
                for name, score in drawn["scores"].items()
            ],
        },
    )


@plot("forecast-band")
def forecast_band():
    calls, figure = handed_over("forecast-band", (predictions, "forecast"))
    drawn, ax = calls["forecast"][0], figure.axes[0]
    known, truth = drawn["past"], drawn["truth"]
    every, came, saved = data.current_forecasts()
    record = data.daily_transport()
    week = slice(0, len(every) - 30, 7)

    def inside(errors):
        """How many of the readings fell in the 50 % and the 90 % band, and how many there are."""
        count = int(np.isfinite(errors).sum())
        share = uncertainty.share_inside(errors, (0.5, 0.9)) if count else np.zeros(2)
        return [*(int(round(n)) for n in share * count), count]

    begin = every[0] - np.timedelta64(60, "D")
    current = {
        "label": "Transport [Sv]",
        "first": days(every[:1])[0],
        "every": 7,
        "past": 60,
        "record_start": days([begin])[0],
        "record": pack(record[begin:].values, 0.01, (1,)),
        "mean": pack(saved["mean"][week], 0.01, (0, 1)),
        "sd": pack(saved["sd"][week], 0.01, (1, 0)),
        "inside": [inside(z) for z in ((came - saved["mean"]) / saved["sd"])[week]],
    }
    counts = np.sum(current["inside"], axis=0)
    current["overall"] = short(counts[:2] / counts[2])
    yield (
        "forecast-band",
        {
            # half of each band, in standard deviations
            "half": {
                str(s): round(float(uncertainty.half_width(s)), 6) for s in (0.5, 0.9)
            },
            "co2": {
                "label": drawn["label"],
                "known": {"days": days(known[0]), "values": short(known[1], 6)},
                "days": days(drawn["time"]),
                "mean": short(drawn["mean"], 6),
                "sd": short(drawn["sd"], 6),
                "truth": short(truth[1], 6),
                "inside": inside(np.asarray((truth[1] - drawn["mean"]) / drawn["sd"])),
                "xlim": short(ax.get_xlim()),
                "ylim": short(ax.get_ylim()),
            },
            "current": current,
        },
    )


@plot("calibration-curve")
def calibration_curve():
    calls, figure = handed_over("calibration-curve", (uncertainty, "calibration_curve"))
    drawn, ax = calls["calibration_curve"][0], figure.axes[0]
    yield (
        "calibration-curve",
        {
            "stated": short(uncertainty.SHARES),
            "maps": {
                name: {"inside": short(share), "colour": SATELLITES[name]}
                for name, (share, _) in drawn["curves"].items()
            },
            "chance": [short(c) for c in drawn["chance"]],
            "ylim": short(ax.get_ylim()),
        },
    )


@plot("fitted-curve")
def fitted_curve():
    calls, figure = handed_over("fitted-curve", (predictions, "fitted_curve"))
    first = calls["fitted_curve"][0]
    yield (
        "fitted-curve",
        {
            "label": first["label"],
            "holds": first["holds"],
            "start": days(first["times"][:1])[0],
            "readings": pack(first["readings"], 0.01, (1,)),
            "doubtful": np.flatnonzero(first["doubtful"]).tolist(),
            "ylim": short(figure.axes[0].get_ylim()),
            "fits": [
                {
                    "name": ax.get_title("left") or ax.get_title(),
                    "curve": pack(call["curve"], 0.01, (1,)),
                    "low": pack(call["band"][0], 0.01, (1,)),
                    "high": pack(call["band"][1], 0.01, (1,)),
                }
                for call, ax in zip(calls["fitted_curve"], figure.axes)
            ],
        },
    )


@plot("scores-by-lead")
def scores_by_lead():
    calls, figure = handed_over("scores-by-lead", (uncertainty, "by_lead"))
    drawn = calls["by_lead"][0]
    yield (
        "scores-by-lead",
        {
            "lead": days_ahead(drawn["lead"]),
            "label": drawn["label"],
            "bands": [
                {
                    "share": share,
                    "inside": short(100 * drawn["inside"][share]),
                    "chance_at": days_ahead(at),
                    "chance": [short(100 * c) for c in chance],
                }
                for share, (at, chance) in drawn["chance"].items()
            ],
            "scores": {
                name: {"score": short(score), "colour": colour}
                for name, (score, colour, _) in drawn["scores"].items()
            },
            "ylim": [short(ax.get_ylim()) for ax in figure.axes],
        },
    )


def days_ahead(lead):
    return [int(d) for d in lead]


@plot("coverage-series")
def coverage_series():
    calls, figure = handed_over("coverage-series", (uncertainty, "coverage_series"))
    drawn, (above, below) = calls["coverage_series"][0], figure.axes
    yield (
        "coverage-series",
        {
            "label": drawn["label"],
            "start": days(drawn["time"][:1])[0],
            "window": [round(x) for x in above.get_xlim()],
            "xlim": [round(x) for x in below.get_xlim()],
            "ylim": short(below.get_ylim()),
            "half": round(float(uncertainty.half_width(0.9)), 6),
            "observed": pack(drawn["observed"], 0.01, (1,)),
            "mean": pack(drawn["mean"], 0.01, (1,)),
            "sd": pack(drawn["sd"], 0.005, (1,)),
            "running": pack(100 * drawn["running"], 0.05, (1,)),
            "chance": [pack(100 * c, 0.05, (1,)) for c in drawn["chance"]],
        },
    )


@plot("mean-and-spread")
def mean_and_spread():
    calls, figure = handed_over("mean-and-spread", (predictions, "mean_and_spread"))
    drawn, axes = calls["mean_and_spread"][0], figure.axes
    yield (
        "mean-and-spread",
        {
            "lon": axis_grid(drawn["lon"]),
            "lat": axis_grid(drawn["lat"]),
            "scales": [
                colours_of(ax.images[0], v) for ax, v in zip(axes, drawn["variables"])
            ],
            "mean": pack(drawn["mean"], 0.02, (1, 1)),
            "sd": pack(drawn["sd"], 0.005, (1, 1)),
            "land": land_of(axes[0]),
        },
    )


@plot("difference-maps")
def difference_maps():
    calls, figure = handed_over(
        "difference-maps", (maps, "difference_maps"), (maps, "add_contours")
    )
    drawn, axes = calls["difference_maps"][0], figure.axes
    yield (
        "difference-maps",
        {
            "lon": axis_grid(drawn["lon"]),
            "lat": axis_grid(drawn["lat"]),
            "names": ["DUACS", "NeurOST"],
            "contour_step": calls["add_contours"][0]["step"],
            "scales": [
                colours_of(ax.images[0], v)
                for ax, v in zip(axes, ("difference", "size_of_difference"))
            ],
            "one": pack(drawn["one"], 1e-3, (1, 1)),
            "two": pack(drawn["two"], 1e-3, (1, 1)),
            "difference": pack(drawn["two"] - drawn["one"], 1e-3, (1, 1)),
        },
    )


@plot("error-maps")
def error_maps():
    calls, figure = handed_over(
        "error-maps", (scores, "binned_rmse"), (maps, "field_map")
    )
    drawn, first = calls["field_map"], calls["binned_rmse"][0]
    count, _, _ = np.histogram2d(
        first["lat"], first["lon"], [first["lat_edges"], first["lon_edges"]]
    )
    yield (
        "error-maps",
        {
            "lon": axis_grid(drawn[0]["lon"]),
            "lat": axis_grid(drawn[0]["lat"]),
            "least": first["least"],
            "scale": colours_of(figure.axes[0].images[0], "error"),
            "readings": pack(count, 1, (0, 0)),
            "maps": [
                {
                    "name": ax.get_title("left") or ax.get_title(),
                    "rmse": pack(d["field"], 0.01, (0, 0)),
                }
                for d, ax in zip(drawn, figure.axes)
            ],
        },
    )


@plot("coverage-map")
def coverage_map():
    calls, figure = handed_over("coverage-map", (uncertainty, "coverage_map"))
    drawn = calls["coverage_map"][0]
    _, doubt = data.natl60_doubt()
    error, sd = figures.set_errors(doubt, figures.FOUR)
    made_up = np.abs(figures.drawn_errors(doubt))
    # the recipe's own steps, for intervals of other sizes too
    intervals = []
    for share in (0.5, 0.6, 0.7, 0.8, 0.9, 0.95):
        half = uncertainty.half_width(share) * sd
        within = np.abs(error) < half
        chance = figures.chance_range((made_up < half).mean(1), axis=None)
        if share == drawn["stated"]:
            assert np.array_equal(within.mean(0), drawn["inside"]) and np.array_equal(
                chance, drawn["chance"]
            )
        intervals.append(
            {
                "stated": share,
                "days": pack(within.sum(0), 1, (1, 1)),
                "chance": short(chance),
                "overall": round(float(within.mean()), 4),
            }
        )
    yield (
        "coverage-map",
        {
            "lon": axis_grid(drawn["lon"]),
            "lat": axis_grid(drawn["lat"]),
            "days": int(error.shape[0]),
            "scale": scale_with_centre(
                figure.axes[0].images[0], "Days inside the interval", "%"
            ),
            "ticks": [0, 30, 60, 90, 95, 100],
            "intervals": intervals,
        },
    )


@plot("argo")
def argo():
    """One float for two plots: the depth section, and the temperature-salinity diagram."""
    section, figure = handed_over("depth-section", (series, "depth_section"))
    water, diagram = handed_over("ts-diagram", (series, "ts_diagram"))
    drawn, points = section["depth_section"][0], water["ts_diagram"][0]
    assert np.array_equal(
        drawn["field"],
        points["temperature"][:, : len(drawn["depth"])].T,
        equal_nan=True,
    )
    ax = diagram.axes[0]
    salinity, temperature = (
        np.linspace(*limits, 80) for limits in (ax.get_xlim(), ax.get_ylim())
    )
    import gsw

    yield (
        "argo",
        {
            "days": short(np.asarray(drawn["time"], "M8[s]").astype(float) / 86400, 9),
            "depth": axis_grid(points["depth"][0]),
            "shown": float(drawn["depth"].max()),
            "contours": drawn["contours"],
            "scale": colours_of(figure.axes[0].collections[0], drawn["variable"]),
            "depth_scale": colours_of(ax.collections[-1])
            | {"title": "Depth", "unit": "m", "extend": "neither"},
            "temperature": pack(points["temperature"], 0.005, (0, 1)),
            "salinity": pack(points["salinity"], 0.001, (0, 1)),
            "xlim": short(ax.get_xlim()),
            "ylim": short(ax.get_ylim()),
            "density": pack(
                gsw.sigma0(*np.meshgrid(salinity, temperature)), 1e-3, (1, 1)
            ),
            "density_step": 0.5,
        },
    )


@plot("density-scatter")
def density_scatter():
    calls, _ = handed_over("density-scatter", (scores, "density_scatter"))
    drawn = calls["density_scatter"][0]
    import matplotlib.pyplot as plt

    track, all_maps = data.withheld_track(), {}
    for name in data.MAPS:
        _, ax = plt.subplots()
        predicted = track[name].values
        if name == "NeurOST":
            assert np.array_equal(predicted, drawn["predicted"])
        scores.density_scatter(
            ax, drawn["observed"], predicted, drawn["label"], bins=drawn["bins"]
        )
        image = ax.collections[0]
        off = np.abs(predicted - drawn["observed"])
        all_maps[name] = {
            "limits": short(ax.get_xlim(), 6),
            "scale": log_scale(image, "Readings per cell", "", "neither"),
            "counts": pack(
                image.get_array().filled(np.nan).reshape(drawn["bins"], -1), 1, (0, 0)
            ),
            "scores": [
                line.rsplit(" ", 1) for line in ax.texts[0].get_text().split("\n")
            ],
            "within": [
                round(float(np.mean(off <= cm / 100)), 4) for cm in range(1, 31)
            ],
        }
    yield "density-scatter", {"maps": all_maps}


@plot("error-by-depth")
def error_by_depth():
    calls, figure = handed_over(
        "error-by-depth", (scores, "error_by_depth"), (scores, "by_depth")
    )
    drawn = calls["error_by_depth"][0]
    yield (
        "error-by-depth",
        {
            "depth": short(drawn["depth"]),
            "edges": short(calls["by_depth"][0]["edges"]),
            "ticks": drawn["ticks"],
            "label": figure.axes[0].get_xlabel(),
            "stated": drawn["stated"],
            "xlim": short(figure.axes[0].get_xlim()),
            "methods": {
                name: {
                    "true": short(true),
                    "stated": short(claimed),
                    "inside": short(100 * inside),
                    "range": [short(r) for r in range_],
                    "colour": colour,
                }
                for name, (true, claimed, inside, range_, colour) in drawn[
                    "methods"
                ].items()
            },
        },
    )


@plot("sources")
def sources():
    """The methane sources, largest first, for two plots: the map and the exceedance curve."""
    calls, figure = handed_over("source-map", (maps, "source_map"))
    curve, plotted = handed_over("exceedance", (scores, "exceedance"))
    drawn, ax = calls["source_map"][0], plotted.axes[0]
    order = np.argsort(drawn["rate"])[::-1]
    rate = drawn["rate"][order]
    assert np.allclose(ax.lines[0].get_xdata(), rate)
    cut = int(curve["exceedance"][0]["share"] * len(rate))
    yield (
        "sources",
        {
            "box": drawn["box"],
            "biggest": drawn["biggest"],
            "points_per_inch": 72,
            "map_inches": round(
                float(figure.axes[0].get_window_extent().width / figure.dpi), 3
            ),
            "scale": log_scale(
                figure.axes[0].collections[-1], "Emission rate", "kg/h", "both"
            ),
            "lon": short(drawn["lon"][order], 7),
            "lat": short(drawn["lat"][order], 6),
            "rate": short(rate, 5),
            "exceed": short(ax.lines[0].get_ydata()),
            "emitted": short(np.cumsum(rate) / rate.sum()),
            "cut": cut,
            "xlim": short(ax.get_xlim()),
            "ylim": short(ax.get_ylim()),
        },
    )


@plot("roc")
def roc():
    calls, _ = handed_over(
        "roc", (predictions, "roc_and_precision"), (predictions, "roc")
    )
    drawn = calls["roc_and_precision"][0]
    happened = drawn["happened"]
    # thousands of corners on a curve of a few hundred pixels: keep those that can be seen
    result = {
        "happened": int(happened.sum()),
        "all": len(happened),
        "warn_at": list(range(101)),
        "methods": {},
    }
    for name, (chance, colour) in drawn["methods"].items():
        false, hits, precision, area = predictions.roc(chance, happened)
        levels = np.unique(chance)[::-1]
        # the last corner whose chance is still at least the warning level
        at = np.searchsorted(-levels, -np.arange(101) / 100, side="right") - 1
        keep = [0]
        for i in range(1, len(hits)):
            if (
                max(
                    abs(hits[i] - hits[keep[-1]]),
                    abs(false[i] - false[keep[-1]]),
                    abs(precision[i] - precision[keep[-1]]),
                )
                > 0.002
                or i == len(hits) - 1
            ):
                keep.append(i)

        def value(curve):
            return short(
                np.where(
                    at < 0,
                    np.nan if curve is precision else 0,
                    curve[np.maximum(at, 0)],
                )
            )

        result["methods"][name] = {
            "colour": colour,
            "area": round(float(area), 3),
            "curve": {
                "false": short(false[keep], 4),
                "hits": short(hits[keep], 4),
                "precision": short(precision[keep], 4),
            },
            "warned": {
                "false": value(false),
                "hits": value(hits),
                "precision": value(precision),
            },
        }
    yield "roc", result


# --- maps ---


def land_rings(resolution, least, box=None):
    """Natural Earth land as `[lon, lat, …]` rings, for maps on a projection."""
    import cartopy.feature as cfeature

    shapes = [
        part
        for shape in cfeature.LAND.with_scale(resolution).geometries()
        for part in getattr(shape, "geoms", [shape])
    ]
    rings = [thin(np.asarray(part.exterior.coords)[:, :2], least) for part in shapes]
    return [np.round(ring, 1).ravel().tolist() for ring in rings if len(ring) > 3]


@plot("land")
def land():
    """The coasts of the world, shared by the maps on a projection."""
    yield "land", {"rings": land_rings("110m", 0.2)}


@plot("derived-maps")
def derived_maps():
    calls, figure = handed_over(
        "derived-maps",
        (maps, "field_map"),
        (maps, "add_contours"),
        (maps, "add_arrows"),
    )
    names = ("ssh", "speed", "vorticity", "strain")
    drawn = {call["variable"]: call for call in calls["field_map"]}
    # height and flow are those of ssh-map.json and currents.json
    yield (
        "derived-maps",
        {
            "lon": axis_grid(drawn["ssh"]["lon"]),
            "lat": axis_grid(drawn["ssh"]["lat"]),
            "contour_step": calls["add_contours"][0]["step"],
            "scales": {
                name: colours_of(ax.images[0], name)
                for name, ax in zip(names, figure.axes)
            },
            "vorticity": pack(drawn["vorticity"]["field"], 0.002, (1, 1)),
            "strain": pack(drawn["strain"]["field"], 0.002, (1, 1)),
        },
    )


@plot("compare-maps")
def compare_maps():
    calls, figure = handed_over(
        "compare-maps",
        (maps, "height_map"),
        (maps, "current_map"),
        (maps, "add_contours"),
    )
    yield (
        "compare-maps",
        {
            "contour_step": calls["add_contours"][0]["step"],
            "scales": {
                "ssh": colours_of(figure.axes[0].images[0], "ssh"),
                "speed": colours_of(figure.axes[2].images[0], "speed"),
            },
            # the products have grids of their own
            "products": [
                {
                    "name": name,
                    "lon": axis_grid(height["lon"]),
                    "lat": axis_grid(height["lat"]),
                    "ssh": pack(height["ssh"], 1e-3, (1, 1)),
                    "east": pack(flow["east"], 5e-3, (1, 1)),
                    "north": pack(flow["north"], 5e-3, (1, 1)),
                }
                for name, height, flow in zip(
                    ("DUACS", "NeurOST"), calls["height_map"], calls["current_map"]
                )
            ],
        },
    )


@plot("cloud-gaps")
def cloud_gaps():
    calls, figure = handed_over("cloud-gaps", (maps, "field_map"))
    drawn = calls["field_map"][0]
    month = np.load(data.DATA / "pathfinder_201805.npz")
    order = np.argsort(month["lat"])
    dates = np.arange("2018-05-22", "2018-05-29", dtype="M8[D]")

    def scene(day):
        """One day's pass, with the kit's own test for a good reading."""
        key = str(day).replace("-", "")
        return np.where(month[f"{key}d_q"] >= 4, month[f"{key}d_t"], np.nan)[order]

    scenes = np.stack([scene(day) for day in dates])
    assert np.array_equal(scenes[3], drawn["field"], equal_nan=True)
    yield (
        "cloud-gaps",
        {
            "lon": axis_grid(drawn["lon"]),
            "lat": axis_grid(drawn["lat"]),
            "days": days(dates),
            "first": 3,
            "missing": short(np.isnan(scenes).mean((1, 2))),
            "scale": colours_of(figure.axes[0].images[0], "sst"),
            "sst": pack(drawn["field"], 0.05, (0, 1)),
        },
    )
    yield "cloud-gaps-week", {"sst": pack(scenes, 0.05, (0, 0, 1))}


@plot("swath")
def swath_strips():
    calls, figure = handed_over("swath", (swath, "swath_strip"))
    strips = calls["swath_strip"]
    steps = {"sla": 2e-3, "speed": 0.02, "vorticity": 0.05}
    yield (
        "swath",
        {
            "step": strips[0]["step"],
            "fields": {
                raw["variable"]: {
                    "scale": colours_of(ax.images[0], raw["variable"]),
                    "raw": pack(raw["field"].T, steps[raw["variable"]], (0, 1)),
                    "filtered": pack(
                        filtered["field"].T, steps[raw["variable"]], (0, 1)
                    ),
                }
                for raw, filtered, ax in zip(
                    strips[::2], strips[1::2], figure.axes[::2]
                )
            },
        },
    )


@plot("track-map")
def track_map():
    calls, figure = handed_over("track-map", (maps, "points_map"))
    drawn, ax = calls["points_map"][0], figure.axes[0]
    start = np.datetime64(figures.DAY)
    passes = {name: data.track(key) for key, name in data.SATELLITES.items()}
    kept = {
        name: p[p.time.between(start, start + np.timedelta64(5, "D"))]
        for name, p in passes.items()
    }
    assert np.array_equal(
        np.concatenate([p.sla.values for p in kept.values()]),
        np.asarray(drawn["values"]),
        equal_nan=True,
    )
    yield (
        "track-map",
        {
            "box": drawn["box"],
            "start": days([start])[0],
            "days": 5,
            "scale": colours_of(ax.collections[0], "sla"),
            "land": land_of(ax, 0.05),
            "satellites": {
                name: {
                    "minute": pack(
                        (p.time.values - start) / np.timedelta64(1, "s") / 60,
                        0.25,
                        (1,),
                    ),
                    "lon": pack(p.lon.values, 0.005, (1,)),
                    "lat": pack(p.lat.values, 0.005, (1,)),
                    "sla": pack(p.sla.values, 1e-3, (1,)),
                }
                for name, p in kept.items()
            },
        },
    )


@plot("global-map")
def global_map():
    calls, figure = handed_over("global-map", (maps, "global_map"))
    drawn = calls["global_map"][0]
    field = drawn["field"]
    with np.errstate(all="ignore"), warnings.catch_warnings():
        warnings.simplefilter("ignore")
        # the page shows half a degree, the mean of the four cells of a quarter
        half = np.nanmean(field.reshape(360, 2, 720, 2), axis=(1, 3))
    yield (
        "global-map",
        {
            "lon": [0.25, 359.75],
            "lat": [-89.75, 89.75],
            "scale": colours_of(figure.axes[0].collections[0], "sst_anomaly"),
            "field": pack(half, 0.1, (0, 1)),
        },
    )


@plot("drifter-paths")
def drifter_paths():
    calls, figure = handed_over(
        "drifter-paths", (maps, "height_map"), (maps, "paths"), (maps, "add_contours")
    )
    drawn, buoys = calls["height_map"][0], calls["paths"][0]
    table = data.drifters()
    middle = np.datetime64("2017-10-15")
    near = table[(table.time - middle).abs() <= np.timedelta64(10, "D")]
    assert np.array_equal(near.lon.values, buoys["lon"])
    yield (
        "drifter-paths",
        {
            "lon": axis_grid(drawn["lon"]),
            "lat": axis_grid(drawn["lat"]),
            "scale": colours_of(figure.axes[0].images[0], "ssh"),
            "contour_step": calls["add_contours"][0]["step"],
            "ssh": pack(drawn["ssh"], 1e-3, (1, 1)),
            "start": days([middle])[0] - 10,
            "days": 20,
            # days since the start, and where the buoy was
            "buoys": [
                {
                    "time": short(
                        (one.time.values - (middle - np.timedelta64(10, "D")))
                        / np.timedelta64(1, "h")
                        / 24
                    ),
                    "lon": short(one.lon.values, 6),
                    "lat": short(one.lat.values, 6),
                    "speed": short(np.hypot(one.east.values, one.north.values), 3),
                }
                for _, one in near.groupby("id")
            ],
        },
    )


# --- time and depth ---


@plot("data-periods")
def data_periods():
    calls, figure = handed_over("data-periods", (series, "data_periods"))
    drawn, ax = calls["data_periods"][0], figure.axes[0]
    bars = {name: [] for name in drawn["records"]}
    rows = list(drawn["records"])
    for patch in ax.patches[len(drawn["uses"]) :]:
        row = rows[len(rows) - 1 - round(patch.get_y() + patch.get_height() / 2)]
        bars[row].append(
            [round(patch.get_x()), round(patch.get_x() + patch.get_width())]
        )
    yield (
        "data-periods",
        {
            "xlim": [round(x) for x in ax.get_xlim()],
            "uses": [
                {"name": name, "from": days([a])[0], "to": days([b])[0]}
                for name, (a, b, _) in drawn["uses"].items()
            ],
            "records": [
                {"name": name, "withheld": "withheld" in name, "bars": bars[name]}
                for name in rows
            ],
        },
    )


@plot("anomaly-bars")
def anomaly_bars():
    calls, figure = handed_over("anomaly-bars", (series, "anomaly_bars"))
    drawn = calls["anomaly_bars"][0]
    yield (
        "anomaly-bars",
        {
            "label": drawn["label"],
            "threshold": drawn["threshold"],
            "months": days(drawn["time"]),
            "anomaly": pack(drawn["anomaly"], 0.01, (1,)),
            "ylim": short(figure.axes[0].get_ylim()),
        },
    )


# --- climate and atmosphere ---


@plot("seasonal-range")
def seasonal_range():
    calls, figure = handed_over("seasonal-range", (climate, "seasonal_range"))
    drawn, ax = calls["seasonal_range"][0], figure.axes[0]
    table = drawn["table"]
    past = table.loc[drawn["normal"]]
    yield (
        "seasonal-range",
        {
            "label": drawn["label"],
            "years": [int(y) for y in table.index],
            "table": pack(table.values, 0.01, (0, 1)),
            "normal": [drawn["normal"].start, drawn["normal"].stop],
            "highlight": drawn["highlight"],
            "median": short(ax.lines[0].get_ydata()),
            "full": [short(past.min()), short(past.max())],
            "usual": [short(past.quantile(q)) for q in (0.1, 0.9)],
            "ylim": short(ax.get_ylim()),
        },
    )


@plot("series-parts")
def series_parts():
    calls, figure = handed_over("series-parts", (climate, "parts_plot"))
    drawn = calls["parts_plot"][0]
    yield (
        "series-parts",
        {
            "unit": drawn["unit"],
            "months": days(drawn["time"]),
            "parts": [
                {
                    "name": name,
                    "colour": colour,
                    "values": pack(values, 0.01, (1,)),
                    "ylim": short(ax.get_ylim()),
                }
                for (name, (values, colour)), ax in zip(
                    drawn["parts"].items(), figure.axes
                )
            ],
        },
    )


@plot("lagged-correlation")
def lagged_correlation():
    calls, figure = handed_over(
        "lagged-correlation", (climate, "lagged_correlation"), (climate, "lag_plot")
    )
    series_, drawn, ax = (
        calls["lagged_correlation"][0],
        calls["lag_plot"][0],
        figure.axes[0],
    )
    yield (
        "lagged-correlation",
        {
            "lags": drawn["lags"].tolist(),
            "r": short(drawn["r"]),
            "chance": round(float(drawn["chance"]), 4),
            "names": [drawn["first"], drawn["second"]],
            "ylim": short(ax.get_ylim()),
            "months": days(data.monthly_sst().time.values),
            "series": [
                pack((v - v.mean()) / v.std(), 0.01, (1,))
                for v in (series_["x"], series_["y"])
            ],
        },
    )


@plot("eof")
def eof():
    calls, figure = handed_over(
        "eof",
        (climate, "world_map"),
        (series, "anomaly_bars"),
        (climate, "leading_pattern"),
    )
    drawn, strength = calls["world_map"][0], calls["anomaly_bars"][0]
    yield (
        "eof",
        {
            "title": figure.axes[0].get_title("left") or figure.axes[0].get_title(),
            "lon": axis_grid(drawn["lon"]),
            "lat": axis_grid(drawn["lat"]),
            "scale": colours_of(figure.axes[0].collections[0], drawn["variable"]),
            "pattern": pack(drawn["field"], 0.002, (0, 1)),
            "months": days(strength["time"]),
            "strength": pack(strength["anomaly"], 0.01, (1,)),
            "label": strength["label"],
            "threshold": strength["threshold"],
        },
    )


@plot("regression-map")
def regression_map():
    calls, figure = handed_over(
        "regression-map",
        (climate, "world_map"),
        (climate, "field_significant"),
        (climate, "add_dots"),
    )
    drawn, p = calls["world_map"][0], calls["field_significant"][0]["p"]
    # for each cell, the strictest of these shares of false alarms at which it still passes
    rates = [0.01, 0.02, 0.05, 0.1, 0.2, 0.4]
    passes = np.stack([climate.field_significant(p, rate) for rate in rates])
    assert np.array_equal(passes[3], calls["add_dots"][0]["where"])
    first = np.where(passes.any(0), passes.argmax(0), len(rates))
    yield (
        "regression-map",
        {
            "title": figure.axes[0].get_title("left") or figure.axes[0].get_title(),
            "lon": axis_grid(drawn["lon"]),
            "lat": axis_grid(drawn["lat"]),
            "scale": colours_of(figure.axes[0].collections[0], drawn["variable"]),
            "slope": pack(drawn["field"], 0.005, (0, 1)),
            "rates": rates,
            "passes": pack(first, 1, (0, 0)),
            "count": [int(w.sum()) for w in passes],
            "sea": int(np.isfinite(p).sum()),
        },
    )


@plot("polar-map")
def polar_map():
    calls, figure = handed_over("polar-map", (climate, "ice_map"))
    drawn = calls["ice_map"][0]
    lat, lon, ice = drawn["lat"], drawn["lon"], drawn["ice"]
    north = lat > 50
    # the size of a cell in million km²
    cell = 6.371**2 * np.cos(np.deg2rad(lat[north])) * np.deg2rad(0.25) ** 2
    cover = np.nan_to_num(ice[north])
    edges = np.arange(5, 100, 5)
    yield (
        "polar-map",
        {
            "title": figure.axes[0].get_title("left") or figure.axes[0].get_title(),
            "lon": axis_grid(lon),
            "lat": axis_grid(lat[north]),
            "south": drawn["south"],
            "edge": drawn["edge"],
            "centre": -45,
            "scale": colours_of(figure.axes[0].collections[0], "ice"),
            "ice": pack(np.where(ice[north] > 0, ice[north], np.nan), 1, (0, 1)),
            "edges": edges.tolist(),
            "area": short([((cover >= e) * cell[:, None]).sum() for e in edges], 4),
        },
    )


@plot("wind-rose")
def wind_rose():
    calls, _ = handed_over("wind-rose", (climate, "wind_rose"))
    drawn = calls["wind_rose"][0]
    import matplotlib.pyplot as plt
    from matplotlib.colors import to_hex

    month = pd.to_datetime(
        pd.read_csv(data.DATA / "midland_wind_2019.csv").time
    ).dt.month.values
    parts = {
        "Whole year": month > 0,
        "Winter": month % 12 < 3,
        "Spring": (month > 2) & (month < 6),
        "Summer": (month > 5) & (month < 9),
        "Autumn": (month > 8) & (month < 12),
    }
    seasons = {}
    for name, chosen in parts.items():
        ax = plt.figure().add_subplot(projection="polar")
        climate.wind_rose(
            ax, drawn["from_degrees"][chosen], drawn["speed"][chosen], drawn["steps"]
        )
        classes = [box.patches for box in ax.containers]
        seasons[name] = {
            "share": [short([bar.get_height() for bar in box]) for box in classes],
            "calm": int(ax.texts[-1].get_text().split()[0]),
            "hours": int(chosen.sum()),
            "top": float(ax.get_ylim()[1]),
        }
    yield (
        "wind-rose",
        {
            "unit": drawn["unit"],
            "classes": [box.get_label() for box in ax.containers],
            "colours": [
                to_hex(box.patches[0].get_facecolor()) for box in ax.containers
            ],
            "seasons": seasons,
        },
    )


@plot("sounding")
def sounding():
    import matplotlib.pyplot as plt

    calls, figure = handed_over("sounding", (climate, "sounding"))
    drawn, ax = calls["sounding"][0], figure.axes[0]
    ground = float(drawn["temperature"][0])

    def plain(values):
        """Without the unit that MetPy adds."""
        return (
            np.asarray([getattr(v, "magnitude", v) for v in np.ravel(values)], float)
            if not hasattr(values, "magnitude")
            else np.ravel(values.magnitude)
        )

    parcels = []
    for warmer in range(-6, 7):
        air = drawn["temperature"].copy()
        air[0] += warmer
        one, cape, cin, base = climate.sounding(
            plt.figure(layout="none"),
            drawn["pressure"],
            air,
            drawn["dew_point"],
            drawn["east"],
            drawn["north"],
        )
        rising = one.lines[2]
        parcels.append(
            {
                "ground": round(ground + warmer, 2),
                "cape": round(float(cape)),
                "cin": round(float(cin)),
                "base": round(float(base), 1),
                "base_t": round(float(plain(one.lines[3].get_xdata())[0]), 2),
                "parcel": short(plain(rising.get_xdata()), 5),
            }
        )
        plt.close(one.figure)
    assert np.allclose(parcels[6]["parcel"], plain(ax.lines[2].get_xdata()), atol=0.01)
    lines = [c for c in ax.collections if hasattr(c, "get_segments")]
    speed = np.hypot(drawn["east"], drawn["north"])
    pick = [
        int(np.argmin(np.abs(drawn["pressure"] - v)))
        for v in np.geomspace(drawn["pressure"][0], 105, 18)
    ]
    yield (
        "sounding",
        {
            "title": ax.get_title("left") or ax.get_title(),
            "xlim": short(ax.get_xlim()),
            "ylim": short(ax.get_ylim()),
            "pressure": short(drawn["pressure"]),
            "temperature": short(drawn["temperature"], 4),
            "dew_point": short(drawn["dew_point"], 4),
            "speed": short(speed, 3),
            "from": short(
                np.rad2deg(np.arctan2(-drawn["east"], -drawn["north"])) % 360, 4
            ),
            "barbs": sorted(set(pick)),
            "usual": 6,
            "parcels": parcels,
            # lines of the diagram: dry air rising, moist air rising, equal moisture
            "guides": [
                [
                    short(np.asarray(s)[:: max(1, len(s) // 24)], 4)
                    for s in c.get_segments()
                ]
                for c in lines[:3]
            ],
        },
    )


# --- ridges ---


def ridge_rows(call, ax):
    """The curves of one ridge plot in rows, read back from its axis, with the middle half."""
    from matplotlib.colors import to_hex

    names = list(call["groups"])
    each = 3 if call["behind"] else 2
    colours = call["colours"]
    grid = ax.lines[1].get_xdata()[::2]
    tops = [
        np.asarray(ax.lines[each * i + 1].get_ydata())[::2] + i
        for i in range(len(names))
    ]
    result = {
        "label": call["label"].split(";")[0],
        "names": names,
        "overlap": call["overlap"],
        "grid": axis_grid(grid),
        "xlim": short(ax.get_xlim()),
        "curves": pack(tops, 0.002, (0, 1)),
        "quarters": [
            short(np.percentile(v[np.isfinite(v)], [25, 50, 75]), 4)
            for v in map(np.asarray, call["groups"].values())
        ],
        "colours": [
            to_hex(c)
            for c in ([colours] * len(names) if isinstance(colours, str) else colours)
        ],
        "notes": call["notes"] and list(call["notes"].values()),
    }
    if each == 3:
        behind = [
            np.asarray(ax.lines[each * i + 2].get_ydata())[::2] + i
            for i in range(len(names))
        ]
        result["behind"] = pack(behind, 0.002, (0, 1))
    return result


def share_above(groups, marks):
    """The share of each group above each mark   [%]."""
    return {
        "marks": short(marks),
        "above": [
            short([100 * np.mean(v > m) for m in marks], 4) for v in groups.values()
        ],
    }


@plot("ridge-decades")
def ridge_decades():
    calls, figure = handed_over("ridge-decades", (ridges, "ridges"))
    call = calls["ridges"][0]
    yield (
        "ridge-decades",
        ridge_rows(call, figure.axes[0])
        | {"mark": figures.HOT, "days": [len(v) for v in call["groups"].values()]}
        | share_above(call["groups"], np.arange(26, 40.1, 0.5)),
    )


@plot("ridge-seasons")
def ridge_seasons():
    calls, figure = handed_over("ridge-seasons", (ridges, "ridges"))
    yield (
        "ridge-seasons",
        {
            "seasons": [
                {"name": ax.get_title("left") or ax.get_title()} | ridge_rows(call, ax)
                for call, ax in zip(calls["ridges"], figure.axes)
            ]
        },
    )


@plot("ridge-months")
def ridge_months():
    calls, figure = handed_over("ridge-months", (ridges, "ridges"))
    call = calls["ridges"][0]
    before = [short(np.percentile(v, [25, 50, 75]), 4) for v in call["behind"].values()]
    yield "ridge-months", ridge_rows(call, figure.axes[0]) | {"before": before}


@plot("ridge-ocean")
def ridge_ocean():
    calls, figure = handed_over("ridge-ocean", (ridges, "ridges"))
    call = calls["ridges"][0]
    yield (
        "ridge-ocean",
        ridge_rows(call, figure.axes[0])
        | {"mark": 1}
        | share_above(call["groups"], np.arange(-1, 3.01, 0.1)),
    )


@plot("ridge-errors")
def ridge_errors():
    calls, figure = handed_over("ridge-errors", (ridges, "ridges"))
    call = calls["ridges"][0]
    marks = np.arange(0.5, 8.1, 0.5)

    def within(groups):
        return [
            short([100 * np.mean(np.abs(v) <= m) for m in marks], 4)
            for v in groups.values()
        ]

    yield (
        "ridge-errors",
        ridge_rows(call, figure.axes[0])
        | {
            "marks": short(marks),
            "within": {
                "measured": within(call["groups"]),
                "stated": within(call["behind"]),
            },
            "rmse": {
                "measured": short(
                    [np.sqrt(np.mean(v**2)) for v in call["groups"].values()], 4
                ),
                "stated": short(
                    [np.sqrt(np.mean(v**2)) for v in call["behind"].values()], 4
                ),
            },
        },
    )


@plot("ridge-spectra")
def ridge_spectra():
    calls, figure = handed_over("ridge-spectra", (ridges, "stacked_curves"))
    call, ax = calls["stacked_curves"][0], figure.axes[0]
    yield "ridge-spectra", {
        "label": call["label"], "names": call["names"], "overlap": call["overlap"],
        "xlim": short(ax.get_xlim()),
        "period": short(call["x"]),
        "curves": pack(np.stack(call["curves"]) / call["height"], 0.001, (0, 1)),
        "inertial": short(ax.lines[-1].get_xdata()),
    }  # fmt: skip


@plot("ridge-lines")
def ridge_lines():
    calls, figure = handed_over("ridge-lines", (ridges, "stacked_curves"))
    call = calls["stacked_curves"][0]
    weeks = data.ssh_maps("NeurOST").time.values[90:300:7]
    assert len(weeks) == len(call["names"])
    yield "ridge-lines", {
        "label": call["label"], "names": call["names"], "overlap": call["overlap"], "height": call["height"],
        "colours": [call["colour"], call["below"]],
        "lon": axis_grid(call["x"]),
        "days": days(weeks),
        "curves": pack(np.stack(call["curves"]), 1e-3, (0, 1)),
    }  # fmt: skip


# --- spectra ---


def by_period(times, periods, values, step):
    """What both wavelet plots share: dates, periods and a field over them."""
    ratio = periods[1:] / periods[:-1]
    assert np.allclose(
        ratio, ratio[0]
    )  # the page counts on even steps of the logarithm
    return {
        "months": days(times),
        "period": short(periods[[0, -1]], 8),
        "field": pack(values, step, (1, 1)),
    }


@plot("frequency-spectrum")
def frequency_spectrum():
    calls, figure = handed_over(
        "frequency-spectrum",
        (spectra, "scale_axis"),
        (spectra, "add_slope"),
        (spectra, "add_interval"),
    )
    ax, slope, bar = figure.axes[0], calls["add_slope"][0], calls["add_interval"][0]
    frequency, power = ax.lines[0].get_data()
    yield "frequency-spectrum", {
        "label": ax.get_ylabel(), "xlim": short(ax.get_xlim()), "ylim": short(ax.get_ylim()),
        "periods": calls["scale_axis"][0]["ticks"],
        "frequency": short(frequency), "power": short(power),
        "interval": short(bar["interval"]), "bar": [bar["x"], bar["y"]],
        "slope": {name: slope[name] for name in ("slope", "start", "end", "power")},
    }  # fmt: skip


@plot("effective-resolution")
def effective_resolution():
    calls, figure = handed_over(
        "effective-resolution", (spectra, "resolution_plot"), (spectra, "scale_axis")
    )
    drawn, ax = calls["resolution_plot"][0], figure.axes[0]
    k, levels = drawn["frequency"], np.arange(5, 100, 5)
    yield "effective-resolution", {
        "label": ax.get_ylabel(), "xlim": short(ax.get_xlim()), "ylim": short(ax.get_ylim()),
        "wavelengths": calls["scale_axis"][0]["ticks"], "k": short(k), "levels": levels.tolist(),
        "maps": {
            name: {"score": short(score), "size": short([spectra.crossing(k, score, level / 100) for level in levels])}
            for name, score in drawn["scores"].items()
        },
    }  # fmt: skip


@plot("space-time-spectrum")
def space_time_spectrum():
    calls, figure = handed_over(
        "space-time-spectrum", (spacetime, "space_time_spectrum")
    )
    drawn, ax = calls["space_time_spectrum"][0], figure.axes[0]
    k, f, power = drawn["k"], drawn["f"], drawn["power"]
    shown_k = slice(0, int(np.sum(1 / k >= ax.get_xlim()[1])) + 1)
    shown_f = slice(0, int(np.sum(1 / f >= ax.get_ylim()[1])) + 1)
    cut = (shown_f, shown_k)
    # each bin holds its power times its width; the share that is at least as long and as slow
    held = np.cumsum(np.cumsum(power, 0), 1)
    yield "space-time-spectrum", {
        "label": drawn["label"], "k": short(k[shown_k]), "f": short(f[shown_f]),
        "xlim": short(ax.get_xlim()), "ylim": short(ax.get_ylim()),
        "power": pack(np.log10(np.maximum(power[cut], 1e-7)), 1e-3, (1, 1)),
        "steps": steps_of(ax.collections[0]),
        "held": pack(100 * held[cut] / held[-1, -1], 0.05, (1, 1)),
    }  # fmt: skip


@plot("wavenumber-frequency")
def wavenumber_frequency():
    calls, figure = handed_over(
        "wavenumber-frequency", (spectra, "wavenumber_frequency_plot")
    )
    drawn, ax = calls["wavenumber_frequency_plot"][0], figure.axes[0]
    k, f, power = drawn["k"], drawn["f"], drawn["power"]
    near = np.abs(k) <= ax.get_xlim()[1] + (k[1] - k[0])
    low = f <= ax.get_ylim()[1] + (f[1] - f[0])
    west, east = power[low][:, k < 0], power[low][:, k > 0]
    yield "wavenumber-frequency", {
        "title": ax.get_title(), "xlim": short(ax.get_xlim()), "ylim": short(ax.get_ylim()),
        "xlabel": ax.get_xlabel(), "ylabel": ax.get_ylabel(),
        "k": axis_grid(1e6 * k[near]), "f": short(f[low][[0, -1]], 8),
        "scale": log_scale(ax.collections[0], *split_unit(drawn["label"]), "both"),
        "power": pack(np.log10(power[low][:, near]), 0.005, (1, 1)),
        "west": short(100 * west.sum(1) / (west.sum(1) + east.sum(1)), 4),
        "west_all": round(float(100 * west.sum() / (west.sum() + east.sum())), 1),
    }  # fmt: skip


def split_unit(label):
    """ "Power [m²]" as its name and its unit."""
    name, _, unit = label.partition(" [")
    return name, unit.rstrip("]")


@plot("wavelet")
def wavelet():
    calls, figure = handed_over("wavelet", (spectra, "wavelet_plot"))
    drawn, ax = calls["wavelet_plot"][0], figure.axes[0]
    index = data.nino34()
    yield (
        "wavelet",
        by_period(
            drawn["time"],
            drawn["periods"],
            np.log10(np.maximum(drawn["power"], 1e-3)),
            0.01,
        )
        | {
            "scale": log_scale(ax.collections[0], "Power / variance", "", "both"),
            "red": short(np.log10(drawn["red_noise"])),
            "trusted": pack(drawn["trusted"], 0.01, (1,)),
            "series": [
                {"name": "Niño 3.4 [°C]", "values": pack(index.values, 0.01, (1,))}
            ],
        },
    )


@plot("wavelet-coherence")
def wavelet_coherence():
    calls, figure = handed_over(
        "wavelet-coherence",
        (scales, "wavelet_coherence_plot"),
        (scales, "wavelet_coherence"),
    )
    drawn, both, ax = (
        calls["wavelet_coherence_plot"][0],
        calls["wavelet_coherence"][0],
        figure.axes[0],
    )
    yield (
        "wavelet-coherence",
        by_period(drawn["time"], drawn["periods"], drawn["r2"], 0.005)
        | {
            "scale": colours_of(ax.collections[0])
            | {"title": "Coherence²", "unit": "", "extend": "neither"},
            "level": short(drawn["level"]),
            "phase": pack(drawn["phase"], 0.02, (0, 1)),
            "every": drawn["every"],
            "trusted": pack(drawn["trusted"], 0.01, (1,)),
            "series": [
                {
                    "name": name,
                    "values": pack(
                        (both[key] - both[key].mean()) / both[key].std(), 0.01, (1,)
                    ),
                }
                for name, key in (
                    ("El Niño", "x"),
                    ("Pacific Decadal Oscillation", "y"),
                )
            ],
        },
    )


@plot("coherence")
def coherence():
    calls, figure = handed_over(
        "coherence", (scales, "coherence_plot"), (spectra, "scale_axis")
    )
    drawn, ax = calls["coherence_plot"][0], figure.axes
    yield "coherence", {
        "xlim": short(ax[0].get_xlim()), "ylim": [short(one.get_ylim()) for one in ax[:2]],
        "wavelengths": calls["scale_axis"][0]["ticks"],
        "k": short(drawn["frequency"]), "chance": round(float(drawn["chance"]), 4),
        "maps": {name: {"coherence": short(r2), "gain": short(gain)} for name, (r2, gain) in drawn["results"].items()},
    }  # fmt: skip


def inertial_period(latitude):
    """Days for one turn of the inertial circle: half a day over the sine of latitude, nearly."""
    turns = (
        2 * figures.OMEGA * np.sin(np.deg2rad(np.abs(latitude))) * 86400 / (2 * np.pi)
    )
    return 1 / np.maximum(turns, 1e-9)


@plot("rotary-spectrum")
def rotary_spectrum():
    calls, figure = handed_over(
        "rotary-spectrum", (scales, "rotary_plot"), (spectra, "scale_axis")
    )
    drawn, ax = calls["rotary_plot"][0], figure.axes[0]
    latitudes = np.arange(10, 66)
    assert np.allclose(1 / inertial_period(np.array([33, 43])), drawn["inertial"])
    yield "rotary-spectrum", {
        "label": drawn["label"], "xlim": short(ax.get_xlim()), "ylim": short(ax.get_ylim()),
        "periods": calls["scale_axis"][0]["ticks"], "inertial": short(drawn["inertial"]),
        "frequency": short(drawn["frequency"]),
        "clockwise": short(drawn["clockwise"]), "anticlockwise": short(drawn["anticlockwise"]),
        "latitudes": latitudes.tolist(), "turn": short(inertial_period(latitudes)),
    }  # fmt: skip


@plot("rotary-latitude")
def rotary_latitude():
    calls, figure = handed_over("rotary-latitude", (scales, "rotary_by_latitude"))
    drawn, ax = calls["rotary_by_latitude"][0], figure.axes
    f, latitude, power = drawn["f"], drawn["latitude"], np.log10(drawn["power"])
    order = np.argsort(np.abs(f))
    halves = [order[(f[order] * sign > 0)] for sign in (-1, 1)]
    known = np.isfinite(power).any(1)
    yield "rotary-latitude", {
        "ylim": short(ax[0].get_ylim()), "xlim": short(sorted(ax[0].get_xlim())),
        "latitude": axis_grid(latitude[known]),
        "f": [short(np.abs(f[half])) for half in halves],
        "scale": log_scale(ax[0].collections[0], "Power", "(m/s)² / (cycle/day)", "both"),
        "power": [pack(power[known][:, half], 0.01, (1, 1)) for half in halves],
        "turn": short(np.where(latitude[known] == 0, np.nan, inertial_period(latitude[known]))),
    }  # fmt: skip


@plot("signal-to-noise")
def signal_to_noise():
    calls, figure = handed_over(
        "signal-to-noise", (swath, "signal_to_noise"), (spectra, "scale_axis")
    )
    drawn, ax = calls["signal_to_noise"][0], figure.axes
    k, ocean = drawn["k"], drawn["signal"]
    levels = [1, 2, 3, 5, 10, 20, 30, 50, 100]
    lines = {"No filter": (drawn["noise"], METHODS["DUACS"])}
    lines |= {
        swath.NAMES[name]: (error, swath.FILTERS[name])
        for name, error in drawn["left"].items()
    }
    yield "signal-to-noise", {
        "labels": [one.get_ylabel() for one in ax[:2]],
        "xlim": short(ax[0].get_xlim()), "ylim": [short(one.get_ylim()) for one in ax[:2]],
        "wavelengths": calls["scale_axis"][0]["ticks"], "k": short(k), "ocean": short(ocean), "levels": levels,
        "filters": {
            name: {
                "colour": colour, "error": short(error), "ratio": short(ocean / error),
                "size": short([drawn["crossing"](k, np.log10(ocean / error), np.log10(level)) for level in levels]),
            }
            for name, (error, colour) in lines.items()
        },
    }  # fmt: skip


@plot("energy-flux")
def energy_flux():
    calls, figure = handed_over(
        "energy-flux", (scales, "flux_plot"), (spectra, "scale_axis")
    )
    ax, drawn = figure.axes[0], calls["flux_plot"][0]["fluxes"]
    yield "energy-flux", {
        "label": ax.get_ylabel(), "xlim": short(ax.get_xlim()), "ylim": short(ax.get_ylim()),
        "wavelengths": calls["scale_axis"][0]["ticks"],
        "k": short(next(iter(drawn.values()))[0]),
        "maps": {name: short(1e9 * flux) for name, (_, flux, _) in drawn.items()},
    }  # fmt: skip


@plot("variogram")
def variogram():
    calls, figure = handed_over("variogram", (scales, "variogram_plot"))
    drawn, ax = calls["variogram_plot"][0], figure.axes[0]
    distance, gamma, model = drawn["distance"], drawn["gamma"], drawn["model"]
    noise, variance, length = drawn["found"]
    line, near = np.linspace(0, distance[-1], 120), distance < 200
    lengths = np.arange(30, 241, 2)
    yield "variogram", {
        "label": ax.get_ylabel(), "xlim": short(ax.get_xlim()), "ylim": short(ax.get_ylim()),
        "distance": short(distance), "gamma": short(gamma),
        "noise": round(float(np.sqrt(noise)), 2), "field": round(float(np.sqrt(variance)), 2),
        "length": round(float(length), 1), "top": round(float(noise + variance), 2),
        "fit": short(model(line, *drawn["found"])),
        "lengths": lengths.tolist(),
        "curves": pack([model(line, noise, variance, one) for one in lengths], 0.2, (1, 1)),
        "miss": short([np.sqrt(np.mean((model(distance, noise, variance, one) - gamma)[near] ** 2)) for one in lengths], 4),
    }  # fmt: skip


# --- predictions ---


@plot("filled-gap")
def filled_gap():
    calls, _ = handed_over("filled-gap", (predictions, "filled_gap"))
    drawn = calls["filled_gap"][0]
    shares = [50, 60, 70, 80, 90, 95, 99]
    yield "filled-gap", {
        "label": drawn["label"], "days": days(drawn["time"][[0, -1]]),
        "readings": pack(drawn["readings"], 0.01, (0,)),
        "mean": pack(drawn["mean"], 0.01, (1,)), "sd": pack(drawn["sd"], 0.002, (1,)),
        "shares": shares, "half": short(stats.norm.ppf(0.5 + np.array(shares) / 200)),
    }  # fmt: skip


@plot("posterior-pair")
def posterior_pair():
    calls, figure = handed_over("posterior-pair", (predictions, "posterior_pair"))
    drawn, ax = calls["posterior_pair"][0], figure.axes
    shares = [10, 20, 30, 40, 50, 60, 70, 80, 90, 95]
    x, y, density, heights = predictions.density_levels(
        drawn["x"], drawn["y"], drawn["box"], [s / 100 for s in shares]
    )
    top = density.max()
    lines = [ax[0].lines[1], ax[1].lines[0], ax[2].lines[0]]
    yield "posterior-pair", {
        "labels": drawn["labels"], "box": drawn["box"], "best": short(drawn["best"]),
        "x": pack(drawn["x"], 0.1, (0,)), "y": pack(drawn["y"], 0.0005, (0,)),
        "grid": [axis_grid(x), axis_grid(y)],
        "density": pack(100 * density[::2, ::2] / top, 0.02, (1, 1)), "thin": [axis_grid(x[::2]), axis_grid(y[::2])],
        "shares": shares, "heights": short(100 * np.array(heights) / top),
        "above": short(lines[1].get_ydata()[::3], 4), "beside": short(lines[2].get_xdata()[::3], 4),
        "sides": [axis_grid(lines[1].get_xdata()[::3]), axis_grid(lines[2].get_ydata()[::3])],
    }  # fmt: skip


# --- scores ---


@plot("taylor-diagram")
def taylor_diagram():
    calls, _ = handed_over("taylor-diagram", (scores, "taylor_diagram"))
    drawn = calls["taylor_diagram"][0]
    observed = drawn["observed"]
    yield (
        "taylor-diagram",
        {
            "top": drawn["top"],
            "least": drawn["least"],
            "spread": round(100 * float(observed.std()), 2),
            "maps": {
                name: {
                    "r": round(float(np.corrcoef(observed, values)[0, 1]), 5),
                    "ratio": round(float(values.std() / observed.std()), 5),
                    "error": round(
                        float((values - observed).std() / observed.std()), 5
                    ),
                }
                for name, values in drawn["predictions"].items()
            },
        },
    )


@plot("score-through-time")
def score_through_time():
    calls, figure = handed_over("score-through-time", (scores, "score_through_time"))
    drawn = calls["score_through_time"][0]
    yield (
        "score-through-time",
        {
            "label": drawn["label"],
            "days": days(drawn["time"]),
            "ylim": short(figure.axes[0].get_ylim()),
            "maps": {
                name: short(np.asarray(values))
                for name, values in drawn["scores"].items()
            },
        },
    )


def world_grid(call, field, step):
    """A field on a grid round the world, from 0 to 360°, and its axes."""
    lon, lat = np.asarray(call["lon"]) % 360, np.asarray(call["lat"])
    order = np.argsort(lon)
    assert np.allclose(np.diff(lon[order]), lon[order][1] - lon[order][0])
    return {
        "lon": axis_grid(lon[order]),
        "lat": axis_grid(lat),
        "field": pack(np.asarray(field)[:, order], step, (0, 1)),
    }


@plot("resolution-map")
def resolution_map():
    calls, figure = handed_over("resolution-map", (maps, "global_map"))
    call = calls["global_map"][0]
    size = np.asarray(call["field"], float)
    area = np.where(np.isfinite(size), np.cos(np.deg2rad(call["lat"]))[:, None], 0)
    sizes = np.arange(80, 621, 20)
    yield (
        "resolution-map",
        world_grid(call, size, 1)
        | {
            "scale": colours_of(figure.axes[0].collections[0], "resolution")
            | {"extend": "both"},
            "sizes": sizes.tolist(),
            "share": short(
                [100 * area[size <= one].sum() / area.sum() for one in sizes], 4
            ),
        },
    )


@plot("gain-map")
def gain_map():
    calls, figure = handed_over(
        "gain-map", (maps, "global_map"), (figures, "blocks_agree")
    )
    call = calls["global_map"][0]
    levels = [0.001, 0.01, 0.05, 0.1, 0.2]
    change, field = calls["blocks_agree"][0]["change"], np.asarray(call["field"])
    known = np.isfinite(field)
    # in how many of the tests, from the strictest on, the difference could still be chance
    unsure = np.array([figures.blocks_agree(change, level) & known for level in levels])
    assert np.array_equal(unsure[2], call["unsure"])
    order = np.argsort(np.asarray(call["lon"]) % 360)
    sure = known & ~unsure
    yield "gain-map", world_grid(call, field, 0.1) | {
        "scale": colours_of(figure.axes[0].collections[0], "gain"),
        "levels": levels, "doubts": pack(unsure.sum(0)[:, order], 1, (0, 1)),
        "known": int(known.sum()),
        "better": [int((one & (field < 0)).sum()) for one in sure],
        "worse": [int((one & (field > 0)).sum()) for one in sure],
    }  # fmt: skip


@plot("scores-by-region")
def scores_by_region():
    calls, figure = handed_over(
        "scores-by-region", (maps, "region_map"), (scores, "scores_by_group")
    )
    call, drawn = calls["region_map"][0], calls["scores_by_group"][0]
    ax = figure.axes[1]
    kind = np.asarray(call["kind"], float)
    area = np.where(kind >= 0, np.cos(np.deg2rad(call["lat"]))[:, None], 0)
    yield "scores-by-region", world_grid(call, np.where(kind >= 0, kind, np.nan), 1) | {
        "label": drawn["label"], "xlim": short(ax.get_xlim()), "ylim": short(ax.get_ylim()),
        "regions": [str(name) for name in drawn["groups"]], "colours": list(call["colours"]),
        "area": short([100 * area[kind == i].sum() / area.sum() for i in range(len(call["colours"]))], 3),
        "maps": {name: {"rmse": short(value), "interval": [short(edge) for edge in edges]} for name, (value, edges) in drawn["scores"].items()},
    }  # fmt: skip


@plot("drift-error")
def drift_error():
    calls, figure = handed_over("drift-error", (scores, "error_growth"))
    drawn, ax = calls["error_growth"][0], figure.axes[0]
    yield "drift-error", {
        "title": ax.get_title(), "label": drawn["label"], "ylim": short(ax.get_ylim()),
        "lead": short(drawn["lead"]), "stay": short(drawn["stay"]),
        "maps": {name: short(values) for name, values in drawn["errors"].items()},
    }  # fmt: skip


@plot("across-swath")
def across_swath():
    calls, figure = handed_over("across-swath", (swath, "across_swath"))
    drawn = calls["across_swath"]
    yield "across-swath", {
        "distance": short(drawn[0]["distance"]),
        "panels": [
            {
                "label": one["label"], "ylim": short(ax.get_ylim()),
                "errors": {"No filter": short(one["raw"])} | {swath.NAMES[n]: short(e) for n, e in one["filtered"].items()},
            }
            for one, ax in zip(drawn, figure.axes)
        ],
        "colours": {"No filter": "#191919"} | {swath.NAMES[n]: colour for n, colour in swath.FILTERS.items()},
    }  # fmt: skip


@plot("value-distribution")
def value_distribution():
    calls, figure = handed_over("value-distribution", (swath, "value_distribution"))
    panels = []
    for call, ax in zip(calls["value_distribution"], figure.axes):
        middle = ax.lines[0].get_xdata()
        marks = np.linspace(0, middle[-1], 41)[1:]
        last = list(call["groups"].values())[-1][0]
        beyond = {
            name: [100 * np.mean(np.abs(v) > m) for m in marks]
            for name, (v, _) in call["groups"].items()
        }
        law = stats.norm(last.mean(), last.std())
        beyond["Normal law"] = 100 * (law.sf(marks) + law.cdf(-marks))
        panels.append({
            "label": ax.get_xlabel() or call["label"], "title": ax.get_title(), "ylim": short(ax.get_ylim()),
            "value": short(middle), "marks": short(marks, 4),
            "density": {line.get_label(): short(line.get_ydata(), 4) for line in ax.lines},
            "beyond": {name: short(share, 3) for name, share in beyond.items()},
            "spread": short([v.std() for v, _ in call["groups"].values()], 3),
        })  # fmt: skip
    yield "value-distribution", {"panels": panels}


@plot("rank-histogram")
def rank_histogram():
    calls, figure = handed_over(
        "rank-histogram", (predictions, "pit"), (predictions, "rank_histogram")
    )
    seen, bins, ax = calls["pit"][0], calls["rank_histogram"][0]["bins"], figure.axes[0]
    count = len(calls["rank_histogram"][0]["ranks"])
    factors = np.arange(50, 151, 5)
    ranks = [
        predictions.pit(seen["observed"], seen["mean"], seen["sd"] * factor / 100)
        for factor in factors
    ]
    heights = np.array(
        [np.histogram(one, bins, (0, 1))[0] * bins / count for one in ranks]
    )
    assert np.allclose(
        heights[factors == 100][0], [bar.get_height() for bar in ax.patches]
    )
    yield "rank-histogram", {
        "count": count, "chance": short([line.get_ydata()[0] for line in ax.lines[:2]]),
        "ylim": short(ax.get_ylim()), "xlabel": ax.get_xlabel(), "ylabel": ax.get_ylabel(),
        "factors": factors.tolist(), "heights": pack(heights, 1e-3, (0, 0)),
        "inside": short([100 * np.mean(np.abs(one - 0.5) < 0.45) for one in ranks], 4),
    }  # fmt: skip


@plot("return-levels")
def return_levels():
    calls, figure = handed_over("return-levels", (scores, "return_levels"))
    ax = figure.axes[0]
    years, level = ax.lines[0].get_data()
    n = len(years)
    band = ax.collections[0].get_paths()[0].vertices
    low, high = band[1 : n + 1, 1], band[n + 2 : 2 * n + 2, 1][::-1]
    assert (
        np.allclose(band[1 : n + 1, 0], years)
        and (low <= level).all()
        and (level <= high).all()
    )
    record = pd.read_csv(data.DATA / "hottest.csv").dropna()
    order = np.argsort(record.y.values)[::-1]
    period, reached = ax.lines[1].get_data()
    assert np.allclose(record.y.values[order], reached)
    yield "return-levels", {
        "title": ax.get_title(), "label": ax.get_ylabel(), "xlim": short(ax.get_xlim()), "ylim": short(ax.get_ylim()),
        "years": short(years), "level": short(level), "low": short(low), "high": short(high),
        "events": [short(period), short(reached), record.t.values[order].astype(int).tolist()],
    }  # fmt: skip


# --- extremes ---


@plot("block-maxima")
def block_maxima():
    calls, figure = handed_over("block-maxima", (extremes, "block_maxima"))
    drawn, ax = calls["block_maxima"][0], figure.axes[0]
    days_, high = drawn["days"].astype("M8[D]"), drawn["values"]
    first = days_[0]
    every = np.full(int((days_[-1] - first).astype(int)) + 1, np.nan)
    every[(days_ - first).astype(int)] = high
    top_days, top = ax.lines[1].get_data()
    yield "block-maxima", {
        "label": drawn["label"], "first": days([first])[0], "ylim": short(ax.get_ylim()),
        "high": pack(every, 0.1, (1,)),
        "years": [int(str(d)[:4]) for d in np.asarray(top_days, "M8[D]")],
        "top": [days(top_days), short(top)],
    }  # fmt: skip


@plot("peaks-over-threshold")
def peaks_over_threshold():
    calls, figure = handed_over("peaks-over-threshold", (extremes, "peaks"))
    drawn, ax = calls["peaks"][0], figure.axes[0]
    high = drawn["values"]
    thresholds, gaps = np.arange(33, 40.1, 0.5), [1, 2, 3, 5, 7, 10]
    chosen = [
        [extremes.decluster(high, t, gap=g).tolist() for t in thresholds] for g in gaps
    ]
    at = chosen[gaps.index(drawn["gap"])][
        int(np.flatnonzero(thresholds == drawn["threshold"])[0])
    ]
    assert np.allclose(ax.lines[-1].get_ydata(), high[at])
    yield "peaks-over-threshold", {
        "label": drawn["label"], "days": days(drawn["days"]), "high": short(high), "ylim": short(ax.get_ylim()),
        "threshold": drawn["threshold"], "gap": drawn["gap"], "thresholds": short(thresholds), "gaps": gaps, "chosen": chosen,
    }  # fmt: skip


@plot("threshold-choice")
def threshold_choice():
    calls, figure = handed_over("threshold-choice", (extremes, "threshold_choice"))
    drawn, axes = calls["threshold_choice"][0], figure.axes
    rows = []
    for ax in axes:
        band = ax.collections[0].get_paths()[0].vertices
        n = len(drawn["thresholds"])
        rows.append({"label": ax.get_ylabel(), "best": short(ax.lines[0].get_ydata()), "low": short(band[1 : n + 1, 1]), "high": short(band[n + 2 : 2 * n + 2, 1][::-1]), "ylim": short(ax.get_ylim())})  # fmt: skip
    yield "threshold-choice", {
        "label": axes[1].get_xlabel(), "thresholds": short(drawn["thresholds"]), "chosen": drawn["chosen"],
        "events": [len(drawn["peaks_at"](t)) for t in drawn["thresholds"]], "panels": rows,
    }  # fmt: skip


@plot("fit-check")
def fit_check():
    calls, figure = handed_over("fit-check", (extremes, "fit_check"))
    drawn, (left, right) = calls["fit_check"][0], figure.axes
    years, maxima = figures.yearly_maxima(figures.ZARAGOZA, "hot")
    assert np.array_equal(maxima, drawn["maxima"])
    order = np.argsort(maxima, kind="stable")
    fitted, observed = right.lines[1].get_data()
    n = len(maxima)
    band = right.collections[0].get_paths()[0].vertices
    bars = left.patches
    yield "fit-check", {
        "label": drawn["label"], "law": [short(v) for v in left.lines[0].get_data()],
        "edges": short([b.get_x() for b in bars] + [bars[-1].get_x() + bars[-1].get_width()]), "bars": short([b.get_height() for b in bars]),
        "xlim": short(left.get_xlim()), "ylim": short(left.get_ylim()),
        "fitted": short(fitted), "observed": short(observed), "years": np.asarray(years)[order].astype(int).tolist(),
        "low": short(band[1 : n + 1, 1]), "high": short(band[n + 2 : 2 * n + 2, 1][::-1]),
        "limits": [short(right.get_xlim()), short(right.get_ylim())],
    }  # fmt: skip


@plot("tail-types")
def tail_types():
    calls, figure = handed_over("tail-types", (extremes, "tail_types"))
    drawn, ax = calls["tail_types"][0], figure.axes[0]
    period, reached = ax.lines[len(drawn["fits"])].get_data()
    years, maxima = figures.yearly_maxima(figures.VALENCIA, "rain")
    assert np.array_equal(np.sort(maxima)[::-1], reached)
    yield "tail-types", {
        "label": drawn["label"], "count": len(maxima), "xlim": short(ax.get_xlim()), "ylim": short(ax.get_ylim()),
        "years": short(ax.lines[0].get_xdata()),
        "laws": {line.get_label(): short(line.get_ydata()) for line in ax.lines[: len(drawn["fits"])]},
        "events": [short(period), short(reached), np.asarray(years)[np.argsort(maxima)[::-1]].astype(int).tolist()],
    }  # fmt: skip


@plot("shape-of-tail")
def shape_of_tail():
    calls, figure = handed_over("shape-of-tail", (extremes, "shape_of_tail"))
    panels = []
    for drawn, ax in zip(calls["shape_of_tail"], figure.axes):
        grid, curve = ax.lines[0].get_data()
        shapes = np.sort(drawn["shapes"])
        panels.append({
            "title": ax.get_title("left") or ax.get_title(), "grid": axis_grid(grid[::2]), "curve": short(curve[::2], 4), "ylim": short(ax.get_ylim()),
            "below": short(100 * np.searchsorted(shapes, np.linspace(-0.45, 0.45, 181), side="right") / len(shapes)),
            "middle": round(float(np.median(shapes)), 3), "range": short(extremes.range_of(shapes), 3),
        })  # fmt: skip
    yield (
        "shape-of-tail",
        {
            "label": figure.axes[1].get_xlabel(),
            "xlim": short(figure.axes[1].get_xlim()),
            "shapes": [-0.45, 0.45],
            "panels": panels,
        },
    )


@plot("warming-maxima")
def warming_maxima():
    calls, figure = handed_over("warming-maxima", (extremes, "warming_maxima"))
    drawn, ax = calls["warming_maxima"][0], figure.axes[0]
    years, _, _, fit, draws = figures.madrid_law()
    grid = ax.lines[0].get_xdata()
    where = fit[0] + fit[1] * grid
    # the edges as the kit draws them, and the slope with its interval
    edges = [
        short(stats.genextreme.ppf(q, -fit[3], where, fit[2]))
        for q in (0.05, 0.25, 0.75, 0.95)
    ]
    band = ax.collections[0].get_paths()[0].vertices
    assert np.allclose(
        band[1 : len(grid) + 1, 1], stats.genextreme.ppf(0.05, -fit[3], where, fit[2])
    )
    yield "warming-maxima", {
        "labels": [ax.get_xlabel(), ax.get_ylabel()], "xlim": short(ax.get_xlim()), "ylim": short(ax.get_ylim()),
        "grid": short(grid), "edges": edges, "median": short(ax.lines[0].get_ydata()),
        "warming": short(drawn["driver"]), "maxima": short(drawn["maxima"]), "years": np.asarray(years).astype(int).tolist(),
        "slope": [round(float(fit[1]), 4), *short(extremes.range_of(draws[:, 1]), 5)],
    }  # fmt: skip


@plot("two-climates")
def two_climates():
    calls, figure = handed_over("two-climates", (extremes, "two_climates"))
    drawn, ax = calls["two_climates"][0], figure.axes[0]
    years, warming, fit, draws = (drawn[n] for n in ("years", "driver", "fit", "draws"))
    periods = np.geomspace(1.03, 500, 60)
    laws = np.array(
        [
            [
                extremes.level(fit, periods, at),
                *extremes.range_of(extremes.level(draws, periods, at)),
            ]
            for at in warming
        ]
    )
    assert np.allclose(
        np.interp(np.log(100), np.log(periods), laws[-1, 0]),
        np.interp(100, *ax.lines[1].get_data()),
        atol=0.02,
    )
    points = ax.collections[-1]
    yield "two-climates", {
        "label": ax.get_ylabel(), "xlim": short(ax.get_xlim()), "ylim": short(ax.get_ylim()), "periods": short(periods),
        "years": np.asarray(years).astype(int).tolist(), "laws": pack(laws, 0.01, (1, 0, 1)),
        "own": short(points.get_offsets()[:, 0]), "maxima": short(drawn["maxima"]),
        "scale": colours_of(points) | {"title": "Year of the maximum", "unit": "", "extend": "neither"},
    }  # fmt: skip


@plot("moving-level")
def moving_level():
    calls, figure = handed_over("moving-level", (extremes, "moving_level"))
    drawn, ax = calls["moving_level"][0], figure.axes[0]
    years, maxima, warming, fit, draws = figures.madrid_law()
    still = extremes.fit_gev(maxima)
    again = extremes.redraw_gev(still, len(maxima))
    levels = {}
    for once in (
        10,
        50,
        100,
        500,
    ):  # the recipe's own steps, for other return periods too
        moving = np.array(
            [
                [
                    extremes.level(fit, once, at)[0],
                    *extremes.range_of(extremes.level(draws, once, at)[:, 0]),
                ]
                for at in warming
            ]
        ).T
        fixed = [
            extremes.level(still, once)[0],
            *extremes.range_of(extremes.level(again, once)[:, 0]),
        ]
        if once == drawn["once_in"]:
            assert np.allclose(moving, drawn["moving"]) and np.allclose(
                fixed, drawn["fixed"]
            )
        levels[once] = {"moving": pack(moving, 0.01, (0, 1)), "fixed": short(fixed)}
    yield (
        "moving-level",
        {
            "label": drawn["label"],
            "xlim": short(ax.get_xlim()),
            "years": np.asarray(years).astype(int).tolist(),
            "maxima": short(maxima),
            "levels": levels,
        },
    )


@plot("changed-period")
def changed_period():
    calls, figure = handed_over("changed-period", (extremes, "changed_period"))
    drawn = calls["changed_period"][0]
    never = drawn["never"]
    years, _, warming, _, draws = figures.madrid_law()
    edges = np.geomspace(1, never, 49)
    heats = np.arange(36, 42.1, 0.5)
    climates = {}
    for name, at in zip(drawn["groups"], (0, -1)):
        rows = []
        for heat in heats:
            periods = extremes.period(draws, heat, warming[at])
            if heat == 39:
                assert np.array_equal(periods, drawn["groups"][name][0])
            shown = np.clip(periods, 1, never * 0.999)
            low, high = np.percentile(shown, [5, 95])
            rows.append({"bars": short(100 * np.histogram(shown, edges)[0] / len(shown), 4), "words": [extremes._round(v) for v in (np.median(periods), low, high)], "middle": short([min(np.median(periods), never)])[0]})  # fmt: skip
        climates[name] = rows
    yield (
        "changed-period",
        {"edges": short(edges), "heats": short(heats), "climates": climates},
    )


@plot("events-since")
def events_since():
    calls, _ = handed_over("events-since", (extremes, "events_since"))
    drawn = calls["events_since"][0]
    days_, high = data.madrid_days()
    limits = {}
    for hot in (34.0, 35.0, 36.0, 37.0, 38.0):
        chosen = days_[extremes.decluster(high, hot)]
        times = 1970 + (chosen - np.datetime64("1970-01-01")).astype(float) / 365.2425
        if hot == figures.HOT:
            assert np.array_equal(times, drawn["times"])
        _, ax = figures.new_figure()
        extremes.events_since(ax, times, drawn["start"], drawn["end"], "")
        when, path = ax.lines[1].get_data()
        band = ax.collections[0].get_paths()[0].vertices
        n = len(when)
        limits[f"{hot:g}"] = {"count": len(times), "path": short(path, 4), "low": short(band[1 : n + 1, 1], 3), "high": short(band[n + 2 : 2 * n + 2, 1][::-1], 3)}  # fmt: skip
    yield (
        "events-since",
        {"start": drawn["start"], "end": drawn["end"], "limits": limits},
    )


@plot("station-levels")
def station_levels():
    calls, figure = handed_over("station-levels", (extremes, "station_levels"))
    drawn = calls["station_levels"][0]
    _, fits, draws = figures.wettest_days()
    chosen = {}
    for once in (10, 50, 100):
        best = np.array([extremes.level(fit, once)[0] for fit in fits])
        ranges = np.array(
            [extremes.range_of(extremes.level(d, once)[:, 0]) for d in draws]
        ).T
        if once == 50:
            assert np.allclose(best, drawn["values"]) and np.allclose(
                ranges[1] - ranges[0], drawn["widths"]
            )
        tops = [float(np.percentile(v, 97)) for v in (best, ranges[1] - ranges[0])]
        chosen[once] = {
            "level": short(best, 4),
            "range": [short(r, 4) for r in ranges],
            "tops": short(tops, 4),
        }
    west, east, south, north = drawn["box"]
    land = next(ax for ax in figure.axes if ax.patches)
    yield "station-levels", {
        "lon": [west, east], "lat": [south, north], "x": short(drawn["lon"]), "y": short(drawn["lat"]), "names": station_names(),
        "scales": [colours_of(ax.collections[0]) | {"title": name.split(" [")[0], "unit": "mm", "extend": "max"} for ax, name in zip(figure.axes, drawn["names"])],
        "levels": chosen, "land": land_near(land, drawn["box"]),
    }  # fmt: skip


def land_near(ax, box):
    """The coasts that the kit drew, cut to a little more than the box of the map."""
    from shapely import Polygon, box as rectangle

    frame = rectangle(box[0] - 0.5, box[2] - 0.5, box[1] + 0.5, box[3] + 0.5)
    pieces = [
        Polygon(patch.get_xy()).buffer(0).intersection(frame) for patch in ax.patches
    ]
    parts = [
        part
        for piece in pieces
        for part in getattr(piece, "geoms", [piece])
        if not part.is_empty
    ]
    return [
        np.round(thin(np.array(part.exterior.coords), 0.02), 2).ravel().tolist()
        for part in parts
    ]


def station_names():
    """The stations of `figures.wettest_days`, in its order."""
    table = data.spain_maxima().query("lat > 35.5").dropna(subset=["rain"])
    names = [
        g.name.iloc[0] if isinstance(g.name, pd.Series) else g["name"].iloc[0]
        for _, g in table.groupby("station_id")
        if len(g) >= 40
    ]
    return [str(n).title() for n in names]


@plot("sorted-stations")
def sorted_stations():
    calls, figure = handed_over("sorted-stations", (extremes, "sorted_stations"))
    drawn = calls["sorted_stations"][0]
    panels = []
    for ax, best, again, name in zip(
        figure.axes, drawn["estimates"], drawn["draws"], drawn["names"]
    ):
        low, high = extremes.range_of(again, axis=1)
        middle, noise = np.median(best), 1.645 * np.median(again.std(1))
        panels.append({"label": name, "best": short(best, 4), "low": short(low, 4), "high": short(high, 4), "noise": short([middle - noise, middle + noise]), "ylim": short(ax.get_ylim())})  # fmt: skip
    yield "sorted-stations", {"names": station_names(), "panels": panels}


# --- uncertainty ---


def in_colour(names):
    return {name: SATELLITES[name] for name in names}


@plot("recalibration")
def recalibration():
    calls, figure = handed_over("recalibration", (uncertainty, "calibration_curve"))
    drawn = calls["calibration_curve"][0]["curves"]
    _, doubt = data.natl60_doubt()
    parts = np.arange(
        0, 1.51, 0.1
    )  # how much of the correction to apply: 0 is none, 1 is all of it
    found = {}
    for name in ("1 altimeter", "1 wide swath (SWOT)"):
        error, sd = figures.set_errors(doubt, name)
        z = error / sd
        factor = np.sqrt(np.mean(z[:21] ** 2))
        curves = np.array(
            [
                uncertainty.share_inside(z[21:] / factor**part, uncertainty.SHARES)
                for part in parts
            ]
        )
        assert np.array_equal(curves[0], drawn[f"{name}, as stated"][0])
        assert np.allclose(
            curves[10], drawn[f"{name}, spread × {factor:.2f}"][0], atol=1e-3
        )
        found[name] = {
            "factor": round(float(factor), 4),
            "factors": short(factor**parts, 3),
            "inside": pack(100 * curves, 0.05, (0, 1)),
        }
    yield (
        "recalibration",
        {
            "stated": short(uncertainty.SHARES),
            "parts": short(100 * parts),
            "ylim": short(figure.axes[0].get_ylim()),
            "maps": found,
            "colours": in_colour(found),
        },
    )


@plot("spread-error")
def spread_error():
    calls, figure = handed_over("spread-error", (uncertainty, "spread_error"))
    groups = calls["spread_error"][0]["groups"]
    yield (
        "spread-error",
        {
            "top": short([figure.axes[0].get_xlim()[1]])[0],
            "maps": {
                name: {"stated": short(pair[0]), "true": short(pair[1])}
                for name, (pair, _) in groups.items()
            },
            "colours": in_colour(groups),
        },
    )


@plot("sharpness")
def sharpness():
    calls, _ = handed_over("sharpness", (uncertainty, "sharpness"))
    drawn = calls["sharpness"][0]
    _, doubt = data.natl60_doubt()
    shares = [0.5, 0.6, 0.7, 0.8, 0.9, 0.95]
    top = max(np.percentile(w, 99.8) for w, *_ in drawn["widths"].values())
    edges = np.linspace(0, top, 70)
    maps_ = {}
    for name in drawn["widths"]:
        error, sd = figures.set_errors(doubt, name)
        rows = {"bars": [], "narrower": [], "mean": [], "inside": []}
        for share in shares:
            width = 2 * uncertainty.half_width(share) * sd
            if share == 0.9:
                assert np.array_equal(width.ravel(), drawn["widths"][name][0])
            rows["bars"].append(short(np.histogram(width, edges, density=True)[0], 3))
            rows["narrower"].append(short([100 * np.mean(width < e) for e in edges], 4))
            rows["mean"].append(round(float(width.mean()), 1))
            rows["inside"].append(
                round(float(100 * np.mean(np.abs(error) < width / 2)), 1)
            )
        maps_[name] = rows
    yield (
        "sharpness",
        {
            "label": drawn["label"],
            "shares": shares,
            "edges": short(edges),
            "maps": maps_,
            "colours": in_colour(maps_),
        },
    )


@plot("ordered-intervals")
def ordered_intervals():
    calls, figure = handed_over("ordered-intervals", (uncertainty, "ordered_intervals"))
    drawn, ax = calls["ordered_intervals"][0], figure.axes[0]
    order = np.argsort(drawn["observed"])
    mean, sd, truth = (
        drawn["mean"][order],
        (drawn["half"] / uncertainty.half_width(0.9))[order],
        drawn["observed"][order],
    )
    _, doubt = data.natl60_doubt()
    lat, lon = np.meshgrid(
        doubt.lat.values[2::6], doubt.lon.values[2::6], indexing="ij"
    )
    shares = [0.5, 0.6, 0.7, 0.8, 0.9, 0.95, 0.99]
    z = uncertainty.half_width(shares)
    yield "ordered-intervals", {
        "label": drawn["label"], "ylim": short(ax.get_ylim()), "shares": shares, "half": short(z, 6),
        "misses": [int(np.sum(np.abs(truth - mean) > one * sd)) for one in z],
        "mean": short(mean), "sd": short(sd), "truth": short(truth), "lon": short(lon.ravel()[order]), "lat": short(lat.ravel()[order]),
    }  # fmt: skip


@plot("worst-block")
def worst_block():
    calls, _ = handed_over("worst-block", (uncertainty, "worst_block"))
    drawn = calls["worst_block"][0]
    _, doubt = data.natl60_doubt()
    error, sd = figures.set_errors(doubt, figures.FOUR)
    made_up = np.abs(figures.drawn_errors(doubt))
    rows = []
    for share in (
        0.5,
        0.6,
        0.7,
        0.8,
        0.9,
        0.95,
    ):  # the recipe's own steps, for other intervals too
        half = uncertainty.half_width(share) * sd
        real = [uncertainty.blocks(np.abs(error) < half, c) for c in (1, 2, 3, 5)]
        fake = [uncertainty.blocks(made_up < half, c) for c in (1, 2, 3, 5)]
        row = {
            "stated": share,
            "truth": [[b.min() for b in real], [b.max() for b in real]],
            "chance": [
                [np.percentile(b.min(-1), 5) for b in fake],
                [np.percentile(b.max(-1), 95) for b in fake],
            ],
        }
        if share == 0.9:
            assert np.allclose(row["truth"], drawn["truth"]) and np.allclose(
                row["chance"], drawn["draws"]
            )
        rows.append(
            {
                k: v if k == "stated" else [short(100 * np.array(r), 4) for r in v]
                for k, v in row.items()
            }
        )
    yield (
        "worst-block",
        {
            "sizes": [s.split("\n") for s in drawn["sizes"]],
            "blocks": [1, 8, 27, 125],
            "intervals": rows,
        },
    )


@plot("error-of-averages")
def error_of_averages():
    calls, figure = handed_over("error-of-averages", (uncertainty, "averages"))
    drawn, ax = calls["averages"][0], figure.axes[0]
    yield "error-of-averages", {"label": drawn["label"], "xlim": short(ax.get_xlim()), "ylim": short(ax.get_ylim()), "side": short(drawn["size"]), "true": short(drawn["true"]), "stated": short(drawn["stated"]), "alone": short(drawn["alone"])}  # fmt: skip


@plot("reliability")
def reliability():
    calls, first = handed_over("reliability", (uncertainty, "reliability"))
    rain, methods = figures.rain_chances()
    happened = rain.observed.values.astype(float)
    found = {}
    for name in ("GP", "Neighbours"):
        chance = methods[name][0]
        figure = first if name == "GP" else figures.plt.figure()
        if name == "GP":
            assert np.array_equal(chance, calls["reliability"][0]["chance"])
        else:
            uncertainty.reliability(figure, chance, happened)
        ax, below = figure.axes
        band = ax.collections[0].get_paths()[0].vertices
        n = (len(band) - 3) // 2
        line = np.round(np.array(ax.lines[1].get_data()), 4)
        turns = corners(line)
        wrong, telling, unknown = uncertainty.score_parts(chance, happened)
        found[name] = {
            "line": [short(line[0][turns]), short(line[1][turns])], "at": axis_grid(band[1 : n + 1, 0]),
            "low": short(band[1 : n + 1, 1], 4), "high": short(band[n + 2 : 2 * n + 2, 1][::-1], 4),
            "bars": [int(p.get_height()) for p in below.patches],
            "parts": short([wrong, telling, unknown, wrong - telling + unknown], 6),
        }  # fmt: skip
    yield "reliability", {"count": len(rain), "methods": found}


def corners(line):
    """The points of a staircase where it changes: both ends of every flat piece."""
    level = line[1]
    change = np.flatnonzero(np.diff(level) != 0)
    keep = np.zeros(len(level), bool)
    keep[[0, -1]] = True
    keep[change] = keep[change + 1] = True
    return keep


@plot("murphy-diagram")
def murphy_diagram():
    calls, figure = handed_over("murphy-diagram", (uncertainty, "murphy_diagram"))
    drawn, ax = calls["murphy_diagram"][0], figure.axes[0]
    happened = drawn["happened"]
    colours = {"GP": "#257de0", "Neighbours": "#f47230", "Always the mean": "#666666"}
    yield "murphy-diagram", {
        "ylim": short(ax.get_ylim()), "limits": short(ax.lines[0].get_xdata()[1:]),
        "loss": {name: short(line.get_ydata()[1:]) for name, line in zip(drawn["methods"], ax.lines)},
        "brier": {name: round(float(np.mean((chance - happened) ** 2)), 4) for name, (chance, *_) in drawn["methods"].items()},
        "colours": colours,
    }  # fmt: skip


@plot("score-plane")
def score_plane():
    calls, figure = handed_over("score-plane", (uncertainty, "score_plane"))
    drawn, ax = calls["score_plane"][0], figure.axes[0]
    yield "score-plane", {
        "labels": ["Discrimination, right is better", "Miscalibration, down is better"], "xlim": short(ax.get_xlim()), "ylim": short(ax.get_ylim()), "unknown": round(float(drawn["unknown"]), 6),
        "scores": [float(text.get_text()) for text in ax.texts],
        "methods": {name: {"whole": short(whole), "folds": [short(f) for f in folds]} for name, (whole, folds, _) in drawn["methods"].items()},
        "colours": {"GP": "#257de0", "Neighbours": "#f47230", "Always the mean": "#666666"},
    }  # fmt: skip


@plot("tail-calibration")
def tail_calibration():
    calls, figure = handed_over("tail-calibration", (uncertainty, "tail_calibration"))
    drawn = calls["tail_calibration"][0]
    yield "tail-calibration", {
        "at": short(drawn["at"]), "ylim": short(figure.axes[0].get_ylim()),
        "laws": {name: {limit: short(ratio, 4) for limit, (ratio, _) in curves.items()} for name, curves in drawn["methods"].items()},
        "count": {limit: int(count) for limit, (_, count) in drawn["methods"]["Gaussian"].items()},
    }  # fmt: skip


@plot("possible-futures")
def possible_futures():
    calls, figure = handed_over("possible-futures", (uncertainty, "possible_series"))
    drawn = calls["possible_series"][0]
    _, _, saved = data.current_forecasts()
    paths = saved["paths"].T
    assert np.array_equal(paths[:12], drawn["paths"])
    yield "possible-futures", {
        "label": drawn["label"], "ylim": short(figure.axes[0].get_ylim()), "past": [days(drawn["past"][0]), short(drawn["past"][1])],
        "days": days(drawn["time"]), "mean": short(drawn["mean"]), "sd": short(drawn["sd"]), "half": round(float(uncertainty.half_width(0.9)), 6),
        "truth": short(drawn["truth"]), "paths": pack(paths, 0.01, (0, 1)),
        "lowest": short(paths.min(1), 4), "average": short(paths.mean(1), 4), "came": short([np.nanmin(drawn["truth"]), np.nanmean(drawn["truth"])], 4),
    }  # fmt: skip


@plot("spread-error-maps")
def spread_error_maps():
    calls, figure = handed_over("spread-error-maps", (uncertainty, "field_map"))
    drawn = calls["field_map"]
    titles = ("Stated error", "True error", "True / stated")
    images = [
        next(
            ax for ax in figure.axes if ax.get_title("left") == t or ax.get_title() == t
        ).images[0]
        for t in ("Stated", "True", "True / stated")
    ]
    scales = [
        colours_of(image) | {"title": title, "unit": unit}
        for image, title, unit in zip(images, titles, ("cm", "cm", ""))
    ]
    yield "spread-error-maps", {
        "lon": axis_grid(drawn[0]["lon"]), "lat": axis_grid(drawn[0]["lat"]), "scales": scales,
        "fields": [pack(d["field"], step, (1, 1)) for d, step in zip(drawn, (0.05, 0.05, 0.01))],
    }  # fmt: skip


@plot("possible-maps")
def possible_maps():
    calls, figure = handed_over("possible-maps", (maps, "height_map"))
    drawn = calls["height_map"]
    _, doubt = data.natl60_doubt()
    day = doubt.sel(map=figures.FOUR).sel(time=figures.SHOWN, method="nearest")
    draws = day.draws.transpose("draw", ...).values / 100
    names = ("field", "ssh", "values")
    fields = [next(d[n] for n in names if n in d) for d in drawn]
    assert np.allclose(draws[:4], fields[2:])
    yield "possible-maps", {
        "lon": axis_grid(doubt.lon.values), "lat": axis_grid(doubt.lat.values), "scale": colours_of(figure.axes[0].images[0], "ssh"),
        "best": pack(fields[0], 0.005, (1, 1)), "truth": pack(fields[1], 0.005, (1, 1)), "draws": pack(draws, 0.01, (0, 1, 1)), "contour": 0.1,
    }  # fmt: skip


@plot("map-with-doubt")
def map_with_doubt():
    from matplotlib.colors import to_hex

    calls, _ = handed_over("map-with-doubt", (uncertainty, "map_with_doubt"))
    drawn = calls["map_with_doubt"][0]
    _, doubt = data.natl60_doubt()
    day = doubt.sel(time=figures.SHOWN, method="nearest")
    limits, steps = drawn["limits"], drawn["steps"]
    # the kit's colours: eight for a sure value, then four, two and one
    fan = []
    for level, edge in enumerate((-1, *steps)):
        count = 2 ** (3 - level)
        middle = limits[0] + (np.arange(count) + 0.5) / count * (limits[1] - limits[0])
        colours = uncertainty.doubtful_colours(
            middle, np.full(count, edge + 1e-6), limits, steps, drawn["cmap"]
        )
        fan.append([to_hex(c)[1:] for c in colours])
    yield "map-with-doubt", {
        "lon": axis_grid(doubt.lon.values), "lat": axis_grid(doubt.lat.values), "limits": limits, "steps": steps, "fan": fan,
        "maps": {str(name): {"value": pack(day.map_.sel(map=name).values / 100, 0.002, (1, 1)), "doubt": pack(day.sd.sel(map=name).values / 100, 0.001, (1, 1))} for name in doubt["map"].values},
    }  # fmt: skip


@plot("front-with-doubt")
def front_with_doubt():
    calls, _ = handed_over("front-with-doubt", (uncertainty, "line_with_doubt"))
    drawn = calls["line_with_doubt"][0]
    z = np.linspace(-3, 3, 61)
    yield "front-with-doubt", {
        "lon": axis_grid(drawn["lon"]), "lat": axis_grid(drawn["lat"]), "level": drawn["level"],
        "mean": pack(drawn["mean"], 0.1, (1, 1)), "sd": pack(drawn["sd"], 0.05, (1, 1)), "truth": pack(drawn["truth"], 0.1, (1, 1)),
        "edges": short(stats.norm.ppf([0.05, 0.25, 0.75, 0.95])), "z": axis_grid(z), "chance": short(100 * stats.norm.cdf(z), 4),
    }  # fmt: skip


@plot("spread-by-scale")
def spread_by_scale():
    calls, figure = handed_over("spread-by-scale", (uncertainty, "spread_by_scale"))
    drawn, ax = calls["spread_by_scale"][0], figure.axes[0]
    k = np.asarray(drawn["k"])
    keep = k > 0
    yield "spread-by-scale", {
        "label": ax.get_ylabel(), "xlim": short(ax.get_xlim()), "ylim": short(ax.get_ylim()), "wavelengths": [1000, 500, 200, 100, 50], "k": short(k[keep]),
        "ocean": short(np.asarray(drawn["truth"])[keep]), "true": short(np.asarray(drawn["error"])[keep]), "stated": short(np.asarray(drawn["stated"])[keep]),
        "chance": [short(np.asarray(c)[keep]) for c in drawn["chance"]],
        "amplitude": short(np.sqrt(np.asarray(drawn["stated"]) / np.asarray(drawn["error"]))[keep], 3),
    }  # fmt: skip


@plot("skill-map")
def skill_map():
    calls, figure = handed_over("skill-map", (maps, "field_map"))
    drawn = calls["field_map"][0]
    truth, doubt = data.natl60_doubt()
    names = (figures.FOUR, "1 wide swath (SWOT)")
    crps = [
        uncertainty.crps_normal(
            *(doubt[n].sel(map=m).values for n in ("map_", "sd")), truth.values
        ).mean(0)
        for m in names
    ]
    rmse = [np.sqrt(np.mean(doubt.error.sel(map=m).values ** 2, axis=0)) for m in names]
    whole = [
        [
            float(
                uncertainty.crps_normal(
                    doubt.map_.sel(map=m).values,
                    doubt.sd.sel(map=m).values,
                    truth.values,
                ).mean()
            )
            for m in names
        ],
        [float(np.sqrt(np.mean(doubt.error.sel(map=m).values ** 2))) for m in names],
    ]
    skill = [100 * (1 - s[1] / s[0]) for s in (crps, rmse)]
    assert np.allclose(skill[0], drawn["field"])
    image = next(ax for ax in figure.axes if ax.images).images[0]
    yield "skill-map", {
        "lon": axis_grid(drawn["lon"]), "lat": axis_grid(drawn["lat"]), "scale": colours_of(image) | {"unit": "%", "extend": "min"},
        "scores": [
            {"name": name, "skill": pack(np.maximum(s, -400), 0.5, (1, 1)), "each": [pack(v, 0.02, (1, 1)) for v in pair], "whole": short(all_, 4), "better": round(float(100 * np.mean(s > 0)), 1)}
            for name, s, pair, all_ in zip(("CRPS", "RMSE"), skill, (crps, rmse), whole)
        ],
    }  # fmt: skip


@plot("coverage-section")
def coverage_section():
    calls, figure = handed_over("coverage-section", (uncertainty, "coverage_section"))
    drawn = calls["coverage_section"][0]
    _, doubt = data.natl60_doubt()
    error, sd = figures.set_errors(doubt, figures.FOUR)
    made_up = np.abs(figures.drawn_errors(doubt))
    intervals = []
    for share in (0.5, 0.6, 0.7, 0.8, 0.9, 0.95):
        half = uncertainty.half_width(share) * sd
        within = np.abs(error) < half
        chance = figures.chance_range((made_up < half).mean(2), axis=None)
        if share == 0.9:
            assert np.array_equal(within.mean(1), drawn["inside"]) and np.allclose(
                chance, drawn["chance"]
            )
        intervals.append(
            {
                "stated": share,
                "count": pack(within.sum(1), 1, (1, 1)),
                "chance": short(chance),
                "overall": round(float(within.mean()), 4),
            }
        )
    yield "coverage-section", {
        "lon": axis_grid(drawn["lon"]), "days": [days(drawn["time"])[0], days(drawn["time"])[-1]], "latitudes": int(error.shape[1]),
        "scale": scale_with_centre(figure.axes[0].collections[0], "Latitudes inside the interval", "%"), "intervals": intervals,
    }  # fmt: skip


@plot("doubt-sections")
def doubt_sections():
    calls, figure = handed_over("doubt-sections", (uncertainty, "time_section"))
    drawn = calls["time_section"]
    _, doubt = data.natl60_doubt()
    some = doubt.sel(map=figures.FOUR).isel(lat=slice(0, None, 5))
    lats = some.lat.values
    middle = int(np.argmin(np.abs(lats - 38)))
    assert np.array_equal(np.abs(some.error.values[:, middle]), drawn[0]["field"])
    images = [ax.collections[0] for ax in figure.axes[:3]]
    yield "doubt-sections", {
        "lon": axis_grid(drawn[0]["lon"]), "days": [days(drawn[0]["time"])[0], days(drawn[0]["time"])[-1]], "latitudes": short(lats), "shown": middle,
        "scales": [colours_of(image) | {"title": title, "unit": unit} for image, title, unit in zip(images, ("Error", "Stated error", "Error / stated"), ("cm", "cm", ""))],
        "error": pack(some.error.transpose("lat", ...).values, 0.2, (0, 1, 1)), "sd": pack(some.sd.transpose("lat", ...).values, 0.1, (0, 1, 1)),
    }  # fmt: skip


@plot("error-by-distance")
def error_by_distance():
    calls, figure = handed_over("error-by-distance", (uncertainty, "error_by_distance"))
    drawn, ax = calls["error_by_distance"][0], figure.axes[0]
    steps = sorted(
        {
            round(float(d), 1)
            for distance, *_ in drawn["groups"].values()
            for d in distance
        }
    )
    found = {}
    for name, (distance, true, stated, _) in drawn["groups"].items():
        place = [steps.index(round(float(d), 1)) for d in distance]
        row = np.full((2, len(steps)), np.nan)
        row[:, place] = true, stated
        found[name] = {"true": short(row[0]), "stated": short(row[1])}
    yield (
        "error-by-distance",
        {
            "label": ax.get_xlabel(),
            "xlim": short(ax.get_xlim()),
            "ylim": short(ax.get_ylim()),
            "distance": steps,
            "maps": found,
            "colours": in_colour(found),
        },
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--kit", type=Path, required=True, help="the kit folder of the plot standards"
    )
    parser.add_argument("plots", nargs="*", help=f"which ones: {', '.join(PLOTS)}")
    chosen = parser.parse_args()
    load_kit(chosen.kit)
    SITE.mkdir(parents=True, exist_ok=True)
    for name in chosen.plots or PLOTS:
        for file, content in PLOTS[name]():
            path = SITE / f"{file}.json"
            path.write_text(
                json.dumps(
                    content, separators=(",", ":"), allow_nan=False, default=float
                )
            )
            print(f"{path.name:28s} {path.stat().st_size / 1000:7.1f} KB")


def load_kit(folder):
    """Import the kit from its folder, and draw in its style."""
    global \
        METHODS, \
        VARIABLES, \
        climate, \
        data, \
        extremes, \
        figures, \
        maps, \
        predictions, \
        ridges, \
        scales, \
        scores, \
        series, \
        spacetime
    global spectra, swath, uncertainty
    sys.path.insert(0, str(folder.resolve()))
    import data
    import figures
    from geoplots import (
        climate, extremes, maps, predictions, ridges, scales, scores, series, spacetime, spectra, swath, uncertainty,
    )  # fmt: skip
    from geoplots.style import METHODS, VARIABLES, use_style

    use_style()


if __name__ == "__main__":
    main()
