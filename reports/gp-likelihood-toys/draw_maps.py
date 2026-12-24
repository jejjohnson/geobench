"""Smooth maps of every target, drawn from the saved fits: nothing is fitted here.

    python draw_maps.py          # reads targets.csv, spain_grid.npz and fits/, writes maps/ and five_targets.png

`five_targets.png` shows the readings alone. The prediction uses the ground height of the grid, so
the mountains show. The grid is 0.04 degrees (about 4 km) and covers mainland Spain and
the Balearic Islands.
"""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from geobench.figures.compact import save_compact_png
from matplotlib.patches import PathPatch
from matplotlib.path import Path as Outline
from saved_fits import load, predict_latent


HERE = Path(__file__).resolve().parent
OUT = HERE / "maps"
table = pd.read_csv(HERE / "targets.csv")
grid = np.load(HERE / "spain_grid.npz")
lon, lat, inside = grid["longitude"], grid["latitude"], grid["is_spain"]
EDGES = [lon[0] - 0.02, lon[-1] + 0.02, lat[0] - 0.02, lat[-1] + 0.02]
LON, LAT = np.meshgrid(lon, lat)
RADIUS = 6371.0  # km
east = RADIUS * np.cos(np.radians(40.0)) * np.radians(LON)
north = RADIUS * np.radians(LAT)
cells = np.column_stack(
    [east.ravel() / 100, north.ravel() / 100, grid["height_m"].ravel() / 1000]
)
nodes, weights = np.polynomial.hermite_e.hermegauss(40)
weights = weights / weights.sum()


def gev_mean(f, fit):
    from math import gamma

    shape = float(fit["shape"])
    return f + float(fit["scale"]) * (gamma(1 - shape) - 1) / shape


LINKS = {
    "same": lambda f, fit: f,
    "chance": lambda f, fit: 1 / (1 + np.exp(-f)),
    "rate": lambda f, fit: np.exp(f),
    "gev": gev_mean,
}


def surface(fit, link):
    """The mean and the standard deviation of the predicted quantity, on the grid."""
    mean, variance = predict_latent(fit, cells)
    values = LINKS[link](mean[:, None] + np.sqrt(variance)[:, None] * nodes, fit)
    centre = values @ weights
    spread = np.sqrt(np.maximum((values - centre[:, None]) ** 2 @ weights, 0))
    return centre.reshape(LON.shape), spread.reshape(LON.shape)


def spain(ax):
    """The coast and the borders, and a patch that cuts a map to them."""
    rings = np.split(grid["border"], np.flatnonzero(np.isnan(grid["border"][:, 0])))
    rings = [r[~np.isnan(r[:, 0])] for r in rings]
    outline = Outline.make_compound_path(*[Outline(r) for r in rings if len(r) > 2])
    cut = PathPatch(
        outline, facecolor="none", edgecolor="#333", lw=0.7, transform=ax.transData
    )
    ax.add_patch(cut)
    ax.set(xlim=(-9.6, 4.6), ylim=(35.8, 44.0), aspect=1.3, xticks=[], yticks=[])
    ax.spines[:].set_visible(False)
    return cut


def smooth(ax, values, **colours):
    image = ax.imshow(
        values,
        origin="lower",
        extent=EDGES,
        interpolation="bicubic",
        aspect=1.3,
        **colours,
    )
    image.set_clip_path(spain(ax))
    return image


def dots(ax, rows, values, size=30, rim=None, **colours):
    rim = rim or ("white" if colours.get("cmap") == "inferno" else "#444")
    return ax.scatter(
        rows["longitude"],
        rows["latitude"],
        c=values,
        s=size,
        edgecolor=rim,
        lw=0.6,
        zorder=3,
        **colours,
    )


def bar(fig, ax, what, label, extend="both"):
    fig.colorbar(
        what,
        ax=ax,
        extend=extend,
        orientation="horizontal",
        shrink=0.75,
        pad=0.02,
        aspect=28,
    ).set_label(label, fontsize=9.5)


def heading(ax, title, line):
    ax.set_title(title, loc="left", fontsize=11.5, fontweight="bold", pad=20)
    ax.text(0, 1.02, line, transform=ax.transAxes, fontsize=9.5, color="#333")


# fit, column, link, what it is, unit, colours
MAPS = [
    (
        "gaussian",
        "mean_high_c",
        "same",
        "Mean daytime high, 2010 to 2019",
        "°C",
        "inferno",
    ),
    (
        "bernoulli",
        "wet_day",
        "chance",
        "Chance of rain on 25 April 2017",
        "probability",
        "YlGnBu",
    ),
    (
        "heavy_poisson",
        "heavy_rain_days",
        "rate",
        "Days with 20 mm of rain or more in 2017",
        "days",
        "YlGnBu",
    ),
    ("gev", "hottest_c", "gev", "Hottest reading of 2017", "°C", "inferno"),
]


def one_target(name, column, link, what, unit, cmap):
    centre, spread = surface(load(HERE / "fits" / f"{name}.all.0.npz"), link)
    rows = table[table[column].notna()]
    hidden = pd.read_csv(HERE / "fits" / f"{name}.squares.predictions.csv").merge(
        table, on="station"
    )
    miss = hidden["gp"] - hidden["observed"]
    fig, ax = plt.subplots(1, 3, figsize=(14, 4.9), layout="constrained")

    both = np.concatenate([centre[inside], rows[column]])
    low, high = (0, 1) if link == "chance" else np.percentile(both, [0.5, 99.5])
    scale = dict(cmap=cmap, vmin=low, vmax=high)
    bar(
        fig,
        ax[0],
        smooth(ax[0], centre, **scale),
        unit,
        "neither" if link == "chance" else "both",
    )
    dots(ax[0], rows, rows[column], **scale)
    heading(
        ax[0], what, "Map: prediction from all stations. Dots: observed, same colours."
    )

    bar(
        fig,
        ax[1],
        smooth(
            ax[1],
            spread,
            cmap="Purples",
            vmin=0,
            vmax=np.percentile(spread[inside], 99.5),
        ),
        unit,
        "max",
    )
    ax[1].scatter(rows["longitude"], rows["latitude"], c="#222", s=4, zorder=3)
    heading(
        ax[1],
        "How unsure the map is",
        "One standard deviation of the predicted value. Dots: stations.",
    )

    spain(ax[2])
    reach = np.percentile(np.abs(miss), 97)
    bar(
        fig,
        ax[2],
        dots(ax[2], hidden, miss, size=34, cmap="RdBu_r", vmin=-reach, vmax=reach),
        f"predicted minus observed, {unit}",
    )
    heading(
        ax[2],
        "Error where the station was hidden",
        f"Whole 200 km squares hidden. Typical error (RMSE) {np.sqrt(np.mean(miss**2)):.2f}.",
    )
    save_compact_png(fig, OUT / f"{name}.png", dpi=150)
    plt.close(fig)


def faulty_station():
    rows = table.sort_values("one_day_flag", na_position="first")  # the fault on top
    fault = rows.iloc[-1]
    maps = {
        n: surface(load(HERE / "fits" / f"{n}.all.0.npz"), "same")[0]
        for n in ("fault_gaussian", "fault_student_ep")
    }
    fig, ax = plt.subplots(1, 3, figsize=(14, 4.9), layout="constrained")
    scale = dict(cmap="inferno", vmin=-6, vmax=20)
    titles = ("Gaussian: bends to the faulty station", "Student-t: ignores it")
    for a, (name, centre), title in zip(ax, maps.items(), titles):
        bar(fig, a, smooth(a, centre, **scale), "°C")
        dots(a, rows, rows["one_day_high_c"], **scale)
        heading(a, title, "Daytime high on 8 March 2016. Dots: observed, same colours.")
    gap = maps["fault_gaussian"] - maps["fault_student_ep"]
    reach = np.abs(gap[inside]).max()
    bar(
        fig,
        ax[2],
        smooth(ax[2], gap, cmap="RdBu_r", vmin=-reach, vmax=reach),
        "°C",
        "neither",
    )
    heading(
        ax[2],
        "Gaussian minus Student-t",
        "The warm patch that one wrong reading makes.",
    )
    for a in ax:
        a.scatter(
            fault["longitude"],
            fault["latitude"],
            s=150,
            facecolor="none",
            edgecolor="#00a0a0",
            lw=2,
            zorder=4,
        )
    save_compact_png(fig, OUT / "student_t.png", dpi=150)
    plt.close(fig)
    print("largest pull of the fault", gap[inside].max().round(1), "°C")


# column, likelihood, what it is, unit, colours
TARGETS = [
    ("mean_high_c", "Gaussian", "Mean daytime high, 2010 to 2019", "°C", "inferno"),
    (
        "wet_day",
        "Bernoulli",
        "Rain (1) or none (0) on 25 April 2017",
        "1 mm or more",
        "YlGnBu",
    ),
    (
        "heavy_rain_days",
        "Poisson",
        "Days with 20 mm of rain or more in 2017",
        "days",
        "YlGnBu",
    ),
    ("hottest_c", "GEV", "Hottest reading of 2017", "°C", "inferno"),
    (
        "one_day_high_c",
        "Student-t",
        "High of 8 March 2016, with one faulty reading",
        "°C",
        "inferno",
    ),
]


def five_targets():
    fig, axes = plt.subplots(2, 3, figsize=(14, 10.4), layout="constrained")
    fig.get_layout_engine().set(h_pad=0.25)
    for ax, (column, likelihood, what, unit, cmap) in zip(axes.flat, TARGETS):
        rows = table[table[column].notna()].sort_values(
            "one_day_flag", na_position="first"
        )  # the fault on top
        spain(ax)
        ax.set_ylim(35, 44)  # as far as Melilla
        bar(
            fig,
            ax,
            dots(ax, rows, rows[column], rim="#444", cmap=cmap),
            unit,
            "neither",
        )
        heading(ax, f"{likelihood} ({len(rows)} stations)", what)
    fault = rows.iloc[-1]
    ax.scatter(
        fault["longitude"],
        fault["latitude"],
        s=150,
        facecolor="none",
        edgecolor="#00a0a0",
        lw=2,
        zorder=4,
    )
    axes.flat[-1].axis("off")
    note = (
        "Each dot is one station. The ring marks the\n"
        f"faulty reading: {fault['one_day_high_c']:.1f} °C at {fault['height_m']:,.0f} m.\n\n"
        "Half the stations are in the north-east, so\nhide whole squares and not random stations."
    )
    axes.flat[-1].text(0.05, 0.75, note, fontsize=11.5, va="top", linespacing=1.6)
    save_compact_png(fig, HERE / "five_targets.png", dpi=130)
    plt.close(fig)


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True)
    for one in MAPS:
        one_target(*one)
    faulty_station()
    five_targets()
