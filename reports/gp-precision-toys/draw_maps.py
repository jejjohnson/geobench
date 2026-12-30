"""Smooth maps of every target, drawn from the saved fits: nothing is fitted here.

    python draw_maps.py [target ...]     # reads data/ and fits/, writes maps/

Needs numpy, scipy, pandas and matplotlib. A field on the lattice is drawn through a cubic
spline, so the map is smooth between nodes that are 5 to 50 km apart; its spread is the one
the fit gives at each place, which dips between the nodes. The hottest reading
follows the height of the ground, so its map was computed on a 10 km grid with the fit.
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
from matplotlib.patches import PathPatch
from matplotlib.path import Path as Outline
from saved_fits import load, posterior_precision, projector
from scipy.interpolate import RectBivariateSpline
from scipy.sparse.linalg import splu


HERE = Path(__file__).resolve().parent
OUT = HERE / "maps"
nodes, weights = np.polynomial.hermite_e.hermegauss(30)
weights = weights / weights.sum()
US = np.load(HERE / "data/us_grid.npz")


def smooth_field(fit, values, east, north):
    """A field on the lattice, read on a map through a cubic spline: (north, east)."""
    axes = [
        fit["corner_km"][k] + np.arange(fit["shape"][k]) * float(fit["spacing_km"])
        for k in (0, 1)
    ]
    return RectBivariateSpline(*axes, values.reshape(fit["shape"]))(east, north).T


def latent_spread(fit, east, north):
    """The sd of `saved_fits.predict_latent` on a whole map, solving once per node, not per place.

    A place reads the four nodes around it, so its variance needs their covariances too: the
    variances of the nodes alone, interpolated, come out too large between them. The map has
    far more places than nodes. The solves go in batches, so no dense matrix is formed.
    """
    place = np.stack(np.meshgrid(east, north), axis=-1).reshape(-1, 2)
    a = projector(fit, place)
    column, weight, by_node = a.indices.reshape(-1, 4), a.data.reshape(-1, 4), a.tocsc()
    factor = splu(
        posterior_precision(fit),
        permc_spec="MMD_AT_PLUS_A",
        options={"SymmetricMode": True},
        diag_pivot_thresh=0.0,
    )
    variance = np.zeros(len(place))
    for start in range(0, a.shape[1], 500):
        part = by_node[:, start : start + 500].tocoo()
        units = np.zeros((a.shape[1], part.shape[1]))
        units[start + np.arange(part.shape[1]), np.arange(part.shape[1])] = 1.0
        covariance = factor.solve(units)  # of every node with the nodes of this batch
        with_place = (
            weight[part.row] * covariance[column[part.row], part.col[:, None]]
        ).sum(1)
        variance += np.bincount(part.row, part.data * with_place, minlength=len(place))
    return np.sqrt(variance).reshape(len(north), len(east))


def surface(fit, link, east, north, height=0.0):
    """Mean and standard deviation of the predicted quantity on a map."""
    mean = (
        smooth_field(fit, fit["latent_mean"], east, north)
        + fit["mean_level"]
        + fit["mean_slope"] * height
    )
    sd = latent_spread(fit, east, north)
    values = link(mean[..., None] + sd[..., None] * nodes, fit)
    centre = values @ weights
    return centre, np.sqrt(np.maximum((values - centre[..., None]) ** 2 @ weights, 0))


def gev_mean(f, fit):
    shape = float(fit["lik.shape"])
    return f + float(fit["lik.scale"]) * (gamma(1 - shape) - 1) / shape


def same(f, fit):
    return f


def frame(ax, title, line, box, states=False):
    ax.set_title(title, loc="left", fontsize=11.5, fontweight="bold", pad=20)
    ax.text(0, 1.015, line, transform=ax.transAxes, fontsize=9, color="#333")
    ax.set(xlim=box[:2], ylim=box[2:], aspect="equal", xticks=[], yticks=[])
    if not states:
        ax.spines[:].set_color("#888")
        return None
    ax.spines[:].set_visible(False)
    rings = np.split(US["states"], np.flatnonzero(np.isnan(US["states"][:, 0])))
    rings = [r[~np.isnan(r[:, 0])] for r in rings]
    outline = Outline.make_compound_path(*[Outline(r) for r in rings if len(r) > 2])
    cut = PathPatch(
        outline,
        facecolor="none",
        edgecolor="#444",
        lw=0.35,
        transform=ax.transData,
        zorder=4,
    )
    ax.add_patch(cut)
    return cut


def picture(ax, values, east, north, cut=None, **colours):
    he, hn = (east[1] - east[0]) / 2, (north[1] - north[0]) / 2
    image = ax.imshow(
        values,
        origin="lower",
        interpolation="bicubic",
        extent=[east[0] - he, east[-1] + he, north[0] - hn, north[-1] + hn],
        **colours,
    )
    if cut is not None:
        image.set_clip_path(cut)
    return image


def bar(fig, ax, what, label, extend="both"):
    fig.colorbar(what, ax=ax, extend=extend, shrink=0.8, pad=0.02, aspect=26).set_label(
        label, fontsize=9
    )


def dots(ax, table, values, size, **colours):
    for land in list(ax.patches):  # so that pale dots show
        ax.add_patch(PathPatch(land.get_path(), facecolor="#dcdcdc", lw=0, zorder=1))
    return ax.scatter(
        table["east_km"], table["north_km"], c=values, s=size, lw=0, zorder=3, **colours
    )


def errors(fig, ax, name, unit, line, box, size, states, reach=None, sample=None):
    hidden = pd.read_csv(HERE / f"fits/{name}.blocks.predictions.csv.gz")
    miss = hidden["gp"] - hidden["observed"]
    reach = reach or np.percentile(np.abs(miss), 97)
    rmse = np.sqrt((miss**2).mean())
    frame(
        ax,
        "Error where readings were hidden",
        f"{line} Typical error (RMSE) {rmse:.2f}.",
        box,
        states,
    )
    bar(
        fig,
        ax,
        dots(ax, hidden, miss, size, cmap="RdBu_r", vmin=-reach, vmax=reach),
        f"predicted minus observed, {unit}",
    )


def stations(name, file, column, link, what, unit, cmap, size, chance=False):
    fit = load(HERE / f"fits/{name}.all.0.npz")
    table = pd.read_csv(HERE / f"data/{file}.csv")
    east, north = US["east_km"], US["north_km"]
    land, box = US["is_land"], (-2400, 2300, -1420, 1620)
    if fit["slope_field"]:  # two fields: their joint spread was computed with the fit
        centre, spread = np.zeros(land.shape), np.zeros(land.shape)
        centre[land] = link(fit["map_mean"], fit)
        spread[land] = np.sqrt(np.maximum(fit["map_variance"], 0))
    else:
        centre, spread = surface(fit, link, east, north)
    fig, ax = plt.subplots(2, 2, figsize=(14, 9.2), layout="constrained")
    ax = ax.ravel()
    low, high = (0, 1) if chance else np.percentile(centre[land], [0.5, 99.5])
    scale = dict(cmap=cmap, vmin=low, vmax=high)
    frame(
        ax[0], f"Observed: {what}", f"{len(table):,} stations, one dot each.", box, True
    )
    bar(
        fig,
        ax[0],
        dots(ax[0], table, table[column], size, **scale),
        unit,
        "neither" if chance else "both",
    )
    cut = frame(
        ax[1],
        "Predicted from all stations",
        "Judge it by the errors at hidden stations, not here.",
        box,
        True,
    )
    bar(
        fig,
        ax[1],
        picture(ax[1], centre, east, north, cut, **scale),
        unit,
        "neither" if chance else "both",
    )
    cut = frame(
        ax[2],
        "How unsure the map is",
        "One standard deviation of the predicted value.",
        box,
        True,
    )
    top = np.percentile(spread[land], 99.5)
    bar(
        fig,
        ax[2],
        picture(ax[2], spread, east, north, cut, cmap="Purples", vmin=0, vmax=top),
        unit,
        "max",
    )
    errors(
        fig,
        ax[3],
        name,
        unit,
        "Whole 200 km squares hidden.",
        box,
        size,
        True,
        1 if chance else None,
    )
    save_compact_png(fig, OUT / f"{name}.png", dpi=130)
    plt.close(fig)


def sources():
    fit = load(HERE / "fits/sources_poisson.all.0.npz")
    table = pd.read_csv(HERE / "data/permian_sources_5km.csv")
    x0, x1, y0, y1 = (
        table.east_km.min(),
        table.east_km.max(),
        table.north_km.min(),
        table.north_km.max(),
    )
    east, north = np.arange(x0, x1 + 0.1, 1.0), np.arange(y0, y1 + 0.1, 1.0)
    centre, spread = surface(fit, lambda f, fit: np.exp(f), east, north)
    cells = np.full((round((y1 - y0) / 5) + 1, round((x1 - x0) / 5) + 1), np.nan)
    at = (
        ((table.north_km - y0) / 5).round().astype(int),
        ((table.east_km - x0) / 5).round().astype(int),
    )
    cells[at] = table.sources
    inside = np.repeat(np.repeat(np.isfinite(cells), 5, 0), 5, 1)[2:-2, 2:-2][
        : len(north), : len(east)
    ]
    centre, spread = np.where(inside, centre, np.nan), np.where(inside, spread, np.nan)
    box = (x0 - 5, x1 + 5, y0 - 5, y1 + 5)
    fig, ax = plt.subplots(2, 2, figsize=(12.5, 11.2), layout="constrained")
    ax = ax.ravel()
    scale = dict(cmap="YlOrRd", vmin=0, vmax=6)
    unit = "sources in a 5 km cell"
    frame(
        ax[0],
        "Observed: methane sources in each 5 km cell",
        "1,756 sources, seen from aircraft in autumn 2019.",
        box,
    )
    grid_e, grid_n = np.arange(x0, x1 + 1, 5.0), np.arange(y0, y1 + 1, 5.0)
    shown = ax[0].pcolormesh(grid_e, grid_n, cells, **scale)
    bar(fig, ax[0], shown, unit, "max")
    frame(ax[1], "Predicted number of sources", "The rate exp(η), from all cells.", box)
    bar(fig, ax[1], picture(ax[1], centre, east, north, **scale), unit, "max")
    frame(ax[2], "How unsure the rate is", "One standard deviation of the rate.", box)
    top = np.nanpercentile(spread, 99.5)
    bar(
        fig,
        ax[2],
        picture(ax[2], spread, east, north, cmap="Purples", vmin=0, vmax=top),
        unit,
        "max",
    )
    errors(
        fig,
        ax[3],
        "sources_poisson",
        "sources",
        "Whole 25 km squares hidden.",
        box,
        22,
        False,
        4,
    )
    save_compact_png(fig, OUT / "sources_poisson.png", dpi=130)
    plt.close(fig)


def sea_map(east, north):
    return np.arange(east.min(), east.max(), 3.0), np.arange(
        north.min(), north.max(), 3.0
    )


def pixels(table, values):
    out = np.full((240, 240), np.nan)
    out[table["row"], table["column"]] = values
    return out


def mesh(ax, table, values, **colours):
    lon, lat = (
        np.linspace(-65 + 1 / 48, -55 - 1 / 48, 240),
        np.linspace(43 - 1 / 48, 33 + 1 / 48, 240),
    )
    east = np.radians(lon + 60) * 6371 * np.cos(np.radians(38))
    return ax.pcolormesh(
        east,
        np.radians(lat - 38) * 6371,
        pixels(table, values),
        rasterized=True,
        **colours,
    )


def sea():
    table = (
        pd.read_csv(HERE / "data/sst_clearest_pass.csv.gz")
        .query("quality >= 4")
        .reset_index(drop=True)
    )
    k = max(range(5), key=lambda i: (table[f"clear_{i}"] == 0).mean())
    fit = load(HERE / f"fits/sst_gaussian.blocks.{k}.npz")
    left, hidden = table.loc[fit["train"]], table.loc[fit["test"]]
    east, north = sea_map(table.east_km, table.north_km)
    centre, spread = surface(fit, same, east, north)
    box = (east[0], east[-1], north[0], north[-1])
    fig, ax = plt.subplots(2, 2, figsize=(12.5, 13.2), layout="constrained")
    ax = ax.ravel()
    low, high = np.percentile(table.sst_c, [0.5, 99.5])
    scale = dict(cmap="inferno", vmin=low, vmax=high)
    frame(
        ax[0],
        "What the model was given",
        f"{len(left):,} clear readings. The clouds of another day hide {len(hidden) / len(table):.0%}.",
        box,
    )
    bar(fig, ax[0], mesh(ax[0], left, left.sst_c, **scale), "°C")
    frame(
        ax[1],
        "Predicted temperature",
        "25 May 2018, daytime, on a map without holes.",
        box,
    )
    bar(fig, ax[1], picture(ax[1], centre, east, north, **scale), "°C")
    frame(
        ax[2],
        "How unsure the map is",
        "One standard deviation of the temperature.",
        box,
    )
    bar(
        fig,
        ax[2],
        picture(
            ax[2],
            spread,
            east,
            north,
            cmap="Purples",
            vmin=0,
            vmax=np.percentile(spread, 99.5),
        ),
        "°C",
        "max",
    )
    miss = fit["test_mean"] - hidden.sst_c.to_numpy()
    frame(
        ax[3],
        "Error at the readings that were hidden",
        f"Typical error (RMSE) {np.sqrt((miss**2).mean()):.2f} °C.",
        box,
    )
    bar(
        fig,
        ax[3],
        mesh(ax[3], hidden, miss, cmap="RdBu_r", vmin=-3, vmax=3),
        "predicted minus observed, °C",
    )
    save_compact_png(fig, OUT / "sst_gaussian.png", dpi=120)
    plt.close(fig)


def faults():
    table = pd.read_csv(HERE / "data/us_faults_20170115.csv")
    fits = {
        n: load(HERE / f"fits/faults_{n}.all.0.npz")
        for n in ("gaussian", "student", "good_only")
    }
    land, box = US["is_land"], (-2400, 2300, -1420, 1620)
    maps = {n: np.full(land.shape, np.nan) for n in fits}
    for n, fit in fits.items():
        maps[n][land] = fit["map_mean"]
    failed = table[table["failed"] == 1]
    fig, ax = plt.subplots(2, 2, figsize=(14, 9.2), layout="constrained")
    ax = ax.ravel()
    scale = dict(cmap="inferno", vmin=-15, vmax=28)
    frame(
        ax[0],
        "Observed: the high of 15 January 2017",
        f"{len(table):,} stations. Circles: the {len(failed)} readings that failed NOAA's checks.",
        box,
        True,
    )
    bar(fig, ax[0], dots(ax[0], table, table["high_c"], 6, **scale), "°C")
    cut = frame(
        ax[1],
        "Predicted with Student-t noise",
        "From all stations, the failed ones too.",
        box,
        True,
    )
    bar(
        fig,
        ax[1],
        picture(ax[1], maps["student"], US["east_km"], US["north_km"], cut, **scale),
        "°C",
    )
    notes = (
        "The faults leave spots at the circles.",
        "No spots at the circles; elsewhere it trusts odd stations less.",
    )
    for a, n, name, note in zip(
        ax[2:], ("gaussian", "student"), ("Gaussian", "Student-t"), notes
    ):
        cut = frame(a, f"{name} map minus the map without faults", note, box, True)
        bar(
            fig,
            a,
            picture(
                a,
                maps[n] - maps["good_only"],
                US["east_km"],
                US["north_km"],
                cut,
                cmap="RdBu_r",
                vmin=-5,
                vmax=5,
            ),
            "°C",
        )
    for a in (ax[0], ax[2], ax[3]):
        a.scatter(
            failed["east_km"],
            failed["north_km"],
            s=90,
            facecolor="none",
            edgecolor="#0a7",
            lw=1.4,
            zorder=5,
        )
    save_compact_png(fig, OUT / "faults_student.png", dpi=130)
    plt.close(fig)


def doubtful(k=0):
    table = pd.read_csv(HERE / "data/sst_doubtful_pass.csv.gz").reset_index(drop=True)
    east, north = sea_map(table.east_km, table.north_km)
    box = (east[0], east[-1], north[0], north[-1])
    fits = {
        n: load(HERE / f"fits/sst_cloudy_{n}.blocks.{k}.npz")
        for n in ("gaussian", "student")
    }
    given, check = (
        table.loc[fits["gaussian"]["train"]],
        table.loc[fits["gaussian"]["test"]],
    )
    fig, ax = plt.subplots(2, 3, figsize=(17, 12), layout="constrained")
    scale = dict(
        cmap="inferno",
        vmin=np.percentile(table.sst_c, 1),
        vmax=np.percentile(table.sst_c, 99.5),
    )
    frame(
        ax[0, 0],
        "What the models were given",
        f"{len(given):,} readings of 14 April 2018, many of them cloud.",
        box,
    )
    mesh(ax[0, 0], given, given.sst_c, **scale)
    frame(
        ax[1, 0],
        "Good readings that were hidden",
        f"{len(check):,} readings to check against.",
        box,
    )
    bar(fig, ax[1, 0], mesh(ax[1, 0], check, check.sst_c, **scale), "°C")
    for c, (name, title) in enumerate(
        (("gaussian", "Gaussian noise"), ("student", "Student-t noise")), 1
    ):
        fit = fits[name]
        centre = smooth_field(fit, fit["latent_mean"], east, north) + fit["mean_level"]
        frame(ax[0, c], f"Predicted with {title}", "The mean of the field.", box)
        shown = picture(ax[0, c], centre, east, north, **scale)
        miss = fit["test_mean"] - check.sst_c.to_numpy()
        frame(
            ax[1, c],
            f"Error with {title}",
            f"At the hidden good readings. Typical error (RMSE) {np.sqrt((miss**2).mean()):.2f} °C.",
            box,
        )
        wrong = mesh(ax[1, c], check, miss, cmap="RdBu_r", vmin=-3, vmax=3)
    bar(fig, ax[0, 2], shown, "°C")
    bar(fig, ax[1, 2], wrong, "predicted minus observed, °C")
    save_compact_png(fig, OUT / "sst_student.png", dpi=110)
    plt.close(fig)


DRAW = {
    "hottest_gev": lambda: stations(
        "hottest_gev",
        "us_hottest_2017",
        "hottest_c",
        gev_mean,
        "hottest reading of 2017",
        "°C",
        "inferno",
        5,
    ),
    "wet_bernoulli": lambda: stations(
        "wet_bernoulli",
        "us_wet_day",
        "wet",
        lambda f, fit: 1 / (1 + np.exp(-f)),
        "1 mm of rain or more, 23 May 2017",
        "chance of a wet day",
        "YlGnBu",
        3,
        True,
    ),
    "heavy_poisson": lambda: stations(
        "heavy_poisson",
        "us_heavy_days_2017",
        "heavy_days",
        lambda f, fit: np.exp(f),
        "days with 50 mm of rain or more in 2017",
        "days",
        "YlGnBu",
        4,
    ),
    "sources": sources,
    "sst": sea,
    "faults": faults,
    "doubtful": doubtful,
}
if __name__ == "__main__":
    OUT.mkdir(exist_ok=True)
    for one in sys.argv[1:] or DRAW:
        DRAW[one]()
