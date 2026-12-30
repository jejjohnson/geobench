"""Smooth maps of every target, drawn from the saved fits: nothing is fitted here.

    python draw_maps.py          # reads the tables, land.npz and fits/, writes maps/

Needs numpy, scipy, pandas and matplotlib.
"""

import sys
from math import gamma
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from geobench.figures.compact import save_compact_png
from matplotlib.collections import PolyCollection

from saved_fits import load, predict_latent

HERE = Path(__file__).resolve().parent
OUT = HERE / "maps"
KM = 0.11119  # 1000 km in a degree
points = np.load(HERE / "land.npz")["rings"]
RINGS = [
    r[~np.isnan(r[:, 0])]
    for r in np.split(points, np.flatnonzero(np.isnan(points[:, 0])))
]
RINGS = [r for r in RINGS if len(r) > 2]
NODES, WEIGHTS = np.polynomial.hermite_e.hermegauss(40)
WEIGHTS = WEIGHTS / WEIGHTS.sum()

# longitudes, latitudes, centre, stretch of longitude
PACIFIC = ((130.0, 285.0), (-20.0, 20.0), (206.5, 0.0), 1.0)
STORMS = ((100.0, 180.0), (0.0, 35.0), (140.0, 17.5), np.cos(np.radians(17.5)))
SARGASSO = ((-74.0, -46.0), (20.0, 36.0), (-60.0, 28.0), np.cos(np.radians(28.0)))


def grid(area, step):
    (w, e), (s, n), (lon0, lat0), stretch = area
    lon, lat = np.arange(w, e + step / 2, step), np.arange(s, n + step / 2, step)
    LON, LAT = np.meshgrid(lon, lat)
    return (
        LON,
        LAT,
        np.column_stack(
            [((LON - lon0) * KM * stretch).ravel(), ((LAT - lat0) * KM).ravel()]
        ),
    )


def surface(name, area, link, step):
    """The mean and the standard deviation of the predicted quantity, on a grid."""
    fit = load(HERE / "fits" / f"{name}.all.0.npz")
    LON, LAT, cells = grid(area, step)
    mean, variance = predict_latent(fit, cells)
    values = link(mean[:, None] + np.sqrt(variance)[:, None] * NODES, fit)
    centre = values @ WEIGHTS
    spread = np.sqrt(np.maximum((values - centre[:, None]) ** 2 @ WEIGHTS, 0))
    return centre.reshape(LON.shape), spread.reshape(LON.shape)


def frame(ax, area, title, line):
    (w, e), (s, n), _, stretch = area
    for shift in (0, 360):
        near = [
            r + [shift, 0]
            for r in RINGS
            if (r[:, 0] + shift).max() > w and (r[:, 0] + shift).min() < e
        ]
        ax.add_collection(
            PolyCollection(
                near, facecolor="#d9d9d6", edgecolor="#555", lw=0.6, zorder=2
            )
        )
    every = 20 if e - w > 60 else 5
    x, y = (
        np.arange(np.ceil(w / every) * every, e + 1, every),
        np.arange(np.ceil(s / 10) * 10, n + 1, 10),
    )
    ax.set(xlim=(w, e), ylim=(s, n), aspect=1 / stretch, xticks=x, yticks=y)
    name = lambda v: (
        "180°"
        if v % 360 == 180
        else f"{(v if v < 180 else 360 - v) if v > 0 else -v:.0f}°{'E' if 0 < v < 180 else 'W'}"
    )
    (
        ax.set_xticklabels([name(v) for v in x]),
        ax.set_yticklabels(
            [f"{abs(v):.0f}°{'N' if v > 0 else 'S' if v < 0 else ''}" for v in y]
        ),
    )
    ax.tick_params(labelsize=8, colors="#555", length=2)
    ax.set_title(title, loc="left", fontsize=11.5, fontweight="bold", pad=18)
    ax.text(0, 1.025, line, transform=ax.transAxes, fontsize=9.2, color="#333")


def smooth(ax, area, values, step, **colours):
    (w, e), (s, n), _, _ = area
    edges = [w - step / 2, e + step / 2, s - step / 2, n + step / 2]
    return ax.imshow(
        values,
        origin="lower",
        extent=edges,
        interpolation="bicubic",
        aspect=ax.get_aspect(),
        zorder=1,
        **colours,
    )


def dots(ax, t, values, size=16, **colours):
    return ax.scatter(
        t.longitude,
        t.latitude,
        c=values,
        s=size,
        edgecolor="#333",
        lw=0.35,
        zorder=3,
        **colours,
    )


def bar(fig, ax, what, label, extend="both"):
    wide = ax.get_xlim()[1] - ax.get_xlim()[0] > 100
    place = (
        dict(orientation="vertical", shrink=0.95, pad=0.01, aspect=16)
        if wide
        else dict(orientation="horizontal", shrink=0.8, pad=0.03, aspect=28)
    )
    fig.colorbar(what, ax=ax, extend=extend, **place).set_label(label, fontsize=9)


def binned(t, dlon, dlat, columns, how="mean", least=1):
    """Averages in boxes, so that a dot stands for something steadier than one reading."""
    keys = [np.floor(t.longitude / dlon), np.floor(t.latitude / dlat)]
    if "satellite_pass" in t:
        keys = keys[1:] + [t.satellite_pass]
    groups = t.groupby([np.asarray(k) for k in keys])
    out = groups[["longitude", "latitude"]].mean()
    for c in columns:
        out[c] = getattr(groups[c], how)()
    return out[groups.size() >= least].reset_index(drop=True)


def blank_other_seas(*maps):
    """No value in the Caribbean, the Gulf of Mexico and the shallow seas north of Australia."""
    lon, lat = grid(PACIFIC, 0.5)[:2]
    out = (
        ((lat > 8.5) & (lon > 276.5))
        | ((lat > 14) & (lon > 268))
        | ((lat > 17) & (lon > 262))
        | ((lat < -2) & (lon < 143))
    )
    for values in maps:
        values[out] = np.nan


def three(
    name,
    area,
    step,
    link,
    what,
    unit,
    cmap,
    seen,
    missed,
    how,
    factor=1.0,
    limits=None,
    signs=False,
    missed_unit=None,
):
    centre, spread = (factor * v for v in surface(name, area, link, step))
    if area is PACIFIC:
        blank_other_seas(centre, spread)
    wide = area[0][1] - area[0][0] > 100
    tall = 1.7 + 4.9 * (area[1][1] - area[1][0]) / (area[0][1] - area[0][0]) / area[3]
    fig, ax = plt.subplots(
        *((3, 1) if wide else (1, 3)),
        figsize=((11, 9.6) if wide else (16, tall)),
        layout="constrained",
    )
    low, high = limits or np.nanpercentile(
        np.r_[centre.ravel(), seen.value], [0.5, 99.5]
    )
    if signs:
        low, high = -max(abs(low), abs(high)), max(abs(low), abs(high))
    scale = dict(cmap=cmap, vmin=low, vmax=high)
    frame(ax[0], area, what, f"Map: prediction. Dots: {how}, same colours.")
    bar(
        fig,
        ax[0],
        smooth(ax[0], area, centre, step, **scale),
        unit,
        "both" if low else "max",
    )
    dots(ax[0], seen, seen.value, **scale)
    frame(
        ax[1],
        area,
        "How unsure the map is",
        "One standard deviation of the predicted value.",
    )
    bar(
        fig,
        ax[1],
        smooth(
            ax[1],
            area,
            spread,
            step,
            cmap="Purples",
            vmin=0,
            vmax=np.nanpercentile(spread, 98),
        ),
        unit,
        "max",
    )
    frame(ax[2], area, "Error where the data was hidden", missed.attrs["line"])
    reach = np.percentile(np.abs(missed.value), 97)
    bar(
        fig,
        ax[2],
        dots(
            ax[2], missed, missed.value, size=22, cmap="RdBu_r", vmin=-reach, vmax=reach
        ),
        f"predicted − observed, {missed_unit or unit}",
    )
    save_compact_png(fig, OUT / f"{name}.png", dpi=130)
    plt.close(fig)


def errors(t, line, digits=".1f"):
    t = t.assign(value=t.gp - t.observed)
    t.attrs["line"] = (
        line + f" Typical error (RMSE) {np.sqrt(np.mean(t.value**2)):{digits}}."
    )
    return t


held = lambda name: pd.read_csv(HERE / "fits" / f"{name}.blocks.predictions.csv")
same = lambda f, fit: f


def sea_level():
    t = pd.read_csv(HERE / "tracks.csv").dropna(subset="sla_cm")
    seen = binned(t, 0, 1.8, ["sla_cm"], least=4).rename(columns={"sla_cm": "value"})
    miss = errors(
        binned(held("sla_gaussian"), 0, 1.8, ["gp", "observed"], least=4),
        "Whole passes hidden; a dot is the two-month average at one place.",
    )
    three(
        "sla_gaussian",
        PACIFIC,
        0.5,
        same,
        "Sea level above normal, 11 October to 9 December 2015",
        "cm",
        "RdBu_r",
        seen,
        miss,
        "two-month averages along the satellite's passes",
        signs=True,
    )


def rain():
    t = pd.read_csv(HERE / "tracks.csv")
    seen = binned(t.drop(columns="satellite_pass"), 6, 4, ["rain"], least=8).rename(
        columns={"rain": "value"}
    )
    miss = errors(
        binned(
            held("rain_bernoulli").drop(columns="satellite_pass"),
            6,
            4,
            ["gp", "observed"],
            least=8,
        ),
        "Whole passes hidden; a dot is the share of rainy readings in 6° by 4°.",
        ".3f",
    )
    three(
        "rain_bernoulli",
        PACIFIC,
        0.5,
        lambda f, fit: 1 / (1 + np.exp(-f)),
        "Chance that the radar meets rain, 11 October to 9 December 2015",
        "probability",
        "YlGnBu",
        seen,
        miss,
        "share of rainy readings in boxes of 6° by 4°",
        limits=(0, 0.25),
    )


def storms():
    factor = 1e5 / (KM * 1000) ** 2 / 4.5  # births per 100,000 km² and decade
    t = pd.read_csv(HERE / "storms.csv")
    seen = binned(t, 5, 5, ["births", "sea_area"], "sum", least=8)
    seen["value"] = factor * seen.births / seen.sea_area
    h = binned(held("births_poisson"), 5, 5, ["gp", "observed"], "sum", least=8)
    miss = errors(h, "Whole 10° squares hidden; births in a 5° box over 45 years.")
    three(
        "births_poisson",
        STORMS,
        0.5,
        lambda f, fit: np.exp(f),
        "Where tropical storms are born, 1980 to 2024",
        "births per 100,000 km² per decade",
        "YlOrRd",
        seen,
        miss,
        "observed in 5° boxes",
        factor=factor,
        limits=(0, float(seen.value.max())),
        missed_unit="births",
    )


def hottest():
    mean = lambda f, fit: (
        f
        + float(fit["scale"])
        * (gamma(1 - float(fit["shape"])) - 1)
        / float(fit["shape"])
    )
    t = pd.read_csv(HERE / "hottest_sea.csv")
    seen = (
        t.groupby(["longitude", "latitude"]).hottest_c.mean().reset_index(name="value")
    )
    miss = errors(
        binned(held("hottest_gev"), 1, 1, ["gp", "observed"]),
        "Whole 5° squares hidden; a dot is the 20-year average.",
        ".2f",
    )
    three(
        "hottest_gev",
        SARGASSO,
        0.25,
        mean,
        "Hottest day of the year, average of 2005 to 2024",
        "°C",
        "inferno",
        seen,
        miss,
        "observed 20-year averages",
    )


def bad_readings():
    area, step = PACIFIC, 0.5
    a, b = (surface(n, area, same, step)[0] for n in ("raw_gaussian", "raw_student"))
    t = pd.read_csv(HERE / "tracks.csv")
    blank_other_seas(a, b)
    bad = t[
        (t.raw_passes_checks == 0)
        & t.raw_cm.notna()
        & ((t.raw_cm - t.raw_cm.median()).abs() > 60)
    ]
    fig, ax = plt.subplots(3, 1, figsize=(11, 9.6), layout="constrained")
    reach = np.nanpercentile(np.abs(b), 99.5)
    for axis, values, title in zip(
        ax, (a, b), ("Gaussian: bends to the bad readings", "Student-t: ignores them")
    ):
        frame(
            axis,
            area,
            title,
            "Sea level above normal, from single readings that no one has checked.",
        )
        bar(
            fig,
            axis,
            smooth(axis, area, values, step, cmap="RdBu_r", vmin=-reach, vmax=reach),
            "cm",
        )
    gap = a - b
    reach = np.nanpercentile(np.abs(gap), 99.5)
    frame(
        ax[2],
        area,
        "Gaussian minus Student-t",
        f"Rings: the {len(bad)} unchecked readings more than 60 cm from the middle value.",
    )
    bar(
        fig,
        ax[2],
        smooth(ax[2], area, gap, step, cmap="RdBu_r", vmin=-reach, vmax=reach),
        "cm",
    )
    ax[2].scatter(
        bad.longitude,
        bad.latitude,
        s=26,
        facecolor="none",
        edgecolor="#008080",
        lw=1.1,
        zorder=4,
    )
    save_compact_png(fig, OUT / "raw_student.png", dpi=130)
    plt.close(fig)
    print("bad", len(bad), "largest pull", np.nanmax(np.abs(gap)).round(1), "cm")


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True)
    for draw in (sea_level, rain, storms, hottest, bad_readings):
        draw()
