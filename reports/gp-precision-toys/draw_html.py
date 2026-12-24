"""Interactive versions of the maps, drawn from the saved fits: nothing is fitted here.

    pixi run dvc repro reports/gp-precision-toys/dvc.yaml     # draws what is out of date
    python draw_html.py [target ...]                          # reads data/ and fits/, writes html/

The predictions are those of `draw_maps.py`; the page is that of `geobench.figures.interactive`.
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from geobench.figures.interactive import colour_scale, write_figure
from draw_maps import US, gev_mean, pixels, same, sea_map, smooth_field, surface
from saved_fits import load
from scipy.ndimage import distance_transform_edt


HERE = Path(__file__).resolve().parent


COUNTRY = dict(
    kind="maps",
    box=[-2400, 2300, -1420, 1620],
    columns=2,
    cut=True,
    albers=True,
    outline=US["states"],
)
SEA = dict(
    kind="maps",
    box=[-65, -55, 33, 43],
    aspect=1 / np.cos(np.radians(38)),
    columns=2,
    axes="lonlat",
)


def on_land(values):
    """A map of the country, carried a few cells past the coast so that the coastline cuts it."""
    away, nearest = distance_transform_edt(~US["is_land"], return_indices=True)
    return np.where(away <= 6, values[tuple(nearest)], np.nan)


def field(values, name, east=US["east_km"], north=US["north_km"], **more):
    return dict(
        kind="field",
        values=values,
        x=east[[0, -1]],
        y=north[[0, -1]],
        name=name,
        **more,
    )


def dots(table, values, name, labels, size=1.9):
    x, y = table["east_km"].to_numpy(), table["north_km"].to_numpy()
    return dict(
        kind="dots",
        x=x,
        y=y,
        values=np.asarray(values, float),
        size=size,
        name=name,
        labels=labels,
    )


def rmse(miss):
    return np.sqrt(np.mean(np.square(miss)))


def panel(title, line, scale, *layers):
    return dict(title=title, line=line, scale=scale, layers=list(layers))


def spread_scale(values, unit):
    return colour_scale("Purples", 0, np.nanpercentile(values, 99.5), unit, "max")


def stations(name, file, column, link, title, what, unit, cmap, note, chance=False):
    fit = load(HERE / f"fits/{name}.all.0.npz")
    table = pd.read_csv(HERE / f"data/{file}.csv")
    land = US["is_land"]
    if fit["slope_field"]:  # two fields: their joint spread was computed with the fit
        centre, spread = np.zeros(land.shape), np.zeros(land.shape)
        centre[land] = link(fit["map_mean"], fit)
        spread[land] = np.sqrt(np.maximum(fit["map_variance"], 0))
    else:
        centre, spread = surface(fit, link, US["east_km"], US["north_km"])
    low, high = (0, 1) if chance else np.percentile(centre[land], [0.5, 99.5])
    scale = colour_scale(cmap, low, high, unit, "neither" if chance else "both")
    hidden = pd.read_csv(HERE / f"fits/{name}.blocks.predictions.csv.gz")
    miss = hidden["gp"] - hidden["observed"]
    reach = 1 if chance else np.percentile(np.abs(miss), 97)
    told = [
        f"observed {o:g}, predicted {p:.2f}"
        for o, p in zip(hidden["observed"], hidden["gp"])
    ]
    write_figure(
        HERE / f"html/{name}.html",
        title,
        note,
        **COUNTRY,
        panels=[
            panel(
                f"Observed: {what}",
                f"{len(table):,} stations, one dot each.",
                scale,
                dots(
                    table,
                    table[column],
                    "observed",
                    ("station " + table["station"]).tolist(),
                ),
            ),
            panel(
                "Predicted from all stations",
                "Judge it by the errors at hidden stations, not here.",
                scale,
                field(on_land(centre), "predicted"),
            ),
            panel(
                "How unsure the map is",
                "One standard deviation of the predicted value.",
                spread_scale(spread[land], unit),
                field(on_land(spread), "standard deviation"),
            ),
            panel(
                "Error where readings were hidden",
                f"Whole 200 km squares hidden. Typical error (RMSE) {rmse(miss):.2f}.",
                colour_scale(
                    "RdBu_r",
                    -reach,
                    reach,
                    f"predicted minus observed, {unit}",
                    "neither" if chance else "both",
                ),
                dots(hidden, miss, "error", told),
            ),
        ],
    )


def hottest():
    stations(
        "hottest_gev",
        "us_hottest_2017",
        "hottest_c",
        gev_mean,
        "Hottest reading of 2017, with a GEV likelihood",
        "hottest reading of 2017",
        "°C",
        "inferno",
        "The model is a GEV whose location is one Gaussian field plus another times the height of the ground. "
        "The map shows the mean of that GEV, and the uncertainty covers its location only, not the spread of a "
        "single year's maximum. The faint dots in the uncertainty come from the model's 60 km lattice.",
    )


def wet():
    stations(
        "wet_bernoulli",
        "us_wet_day",
        "wet",
        lambda f, fit: 1 / (1 + np.exp(-f)),
        "Chance of a wet day on 23 May 2017, with a Bernoulli likelihood",
        "1 mm of rain or more (1) or less (0)",
        "chance of a wet day",
        "YlGnBu",
        "The faint grid in the uncertainty is the model's 50 km lattice.",
        chance=True,
    )


def heavy():
    stations(
        "heavy_poisson",
        "us_heavy_days_2017",
        "heavy_days",
        lambda f, fit: np.exp(f),
        "Days with 50 mm of rain or more in 2017, with a Poisson likelihood",
        "days with 50 mm of rain or more",
        "days",
        "YlGnBu",
        "The faint grid in the uncertainty is the model's 50 km lattice.",
    )


def faults():
    table = pd.read_csv(HERE / "data/us_faults_20170115.csv")
    maps = {}
    for name in ("gaussian", "student", "good_only"):
        maps[name] = np.zeros(US["is_land"].shape)
        maps[name][US["is_land"]] = load(HERE / f"fits/faults_{name}.all.0.npz")[
            "map_mean"
        ]
    failed = table[table["failed"] == 1]
    ring = dict(
        kind="rings",
        x=failed["east_km"].to_numpy(),
        y=failed["north_km"].to_numpy(),
        name="failed a check",
        labels=[
            f"{s} failed, read {v:g} °C"
            for s, v in zip(failed["station"], failed["high_c"])
        ],
    )
    scale, gap = (
        colour_scale("inferno", -15, 28, "°C"),
        colour_scale("RdBu_r", -5, 5, "°C"),
    )
    write_figure(
        HERE / "html/faults_student.html",
        "High of 15 January 2017, with broken thermometers left in",
        "With Gaussian noise the broken thermometers leave spots on the map, and with Student-t noise they do not.",
        **COUNTRY,
        panels=[
            panel(
                "Observed: the high of the day",
                f"{len(table):,} stations. Circles: the {len(failed)} readings that failed NOAA's checks.",
                scale,
                dots(
                    table,
                    table["high_c"],
                    "observed",
                    ("station " + table["station"]).tolist(),
                    2.2,
                ),
                ring,
            ),
            panel(
                "Predicted with Student-t noise",
                "From all stations, the failed ones too.",
                scale,
                field(on_land(maps["student"]), "predicted"),
            ),
            panel(
                "Gaussian map minus the map without faults",
                "The faults leave spots at the circles.",
                gap,
                field(
                    on_land(maps["gaussian"] - maps["good_only"]),
                    "Gaussian minus clean",
                ),
                ring,
            ),
            panel(
                "Student-t map minus the map without faults",
                "No spots at the circles; elsewhere it trusts odd stations less.",
                gap,
                field(
                    on_land(maps["student"] - maps["good_only"]),
                    "Student-t minus clean",
                ),
                ring,
            ),
        ],
    )


def degrees(east, north):
    """The sea's flat map in kilometres is a stretched longitude and latitude."""
    return -60 + np.degrees(east / (6371 * np.cos(np.radians(38)))), 38 + np.degrees(
        north / 6371
    )


def seen(table, values, name):
    """Satellite pixels, drawn as they are: 240 by 240 cells of 1/24 degree."""
    edge = 5 - 1 / 48
    return field(
        pixels(table, values)[::-1],
        name,
        np.array([-60 - edge, -60 + edge]),
        np.array([38 - edge, 38 + edge]),
        cells=True,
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
    lon, lat = degrees(east, north)
    miss = fit["test_mean"] - hidden.sst_c.to_numpy()
    scale = colour_scale("inferno", *np.percentile(table.sst_c, [0.5, 99.5]), "°C")
    write_figure(
        HERE / "html/sst_gaussian.html",
        "Gulf Stream surface temperature on 25 May 2018, with a Gaussian likelihood",
        "The clouds of another day were laid over the clearest satellite pass, and the model filled them in.",
        **SEA,
        panels=[
            panel(
                "What the model was given",
                f"{len(left):,} clear readings. The clouds of another day hide {len(hidden) / len(table):.0%}.",
                scale,
                seen(left, left.sst_c, "observed"),
            ),
            panel(
                "Predicted temperature",
                "Daytime, on a map without holes.",
                scale,
                field(centre, "predicted", lon, lat),
            ),
            panel(
                "How unsure the map is",
                "One standard deviation of the temperature.",
                spread_scale(spread, "°C"),
                field(spread, "standard deviation", lon, lat),
            ),
            panel(
                "Error at the readings that were hidden",
                f"Typical error (RMSE) {rmse(miss):.2f} °C.",
                colour_scale("RdBu_r", -3, 3, "predicted minus observed, °C"),
                seen(hidden, miss, "error"),
            ),
        ],
    )


def doubtful(k=0):
    table = pd.read_csv(HERE / "data/sst_doubtful_pass.csv.gz").reset_index(drop=True)
    east, north = sea_map(table.east_km, table.north_km)
    lon, lat = degrees(east, north)
    fits = {
        n: load(HERE / f"fits/sst_cloudy_{n}.blocks.{k}.npz")
        for n in ("gaussian", "student")
    }
    given, check = (
        table.loc[fits["gaussian"]["train"]],
        table.loc[fits["gaussian"]["test"]],
    )
    scale = colour_scale("inferno", *np.percentile(table.sst_c, [1, 99.5]), "°C")
    above = [
        panel(
            "What the models were given",
            f"{len(given):,} readings, many of them cloud.",
            scale,
            seen(given, given.sst_c, "observed"),
        )
    ]
    below = [
        panel(
            "Good readings that were hidden",
            f"{len(check):,} readings to check against.",
            scale,
            seen(check, check.sst_c, "observed"),
        )
    ]
    for name, noise in (("gaussian", "Gaussian noise"), ("student", "Student-t noise")):
        fit = fits[name]
        centre = smooth_field(fit, fit["latent_mean"], east, north) + fit["mean_level"]
        miss = fit["test_mean"] - check.sst_c.to_numpy()
        above.append(
            panel(
                f"Predicted with {noise}",
                "The mean of the field.",
                scale,
                field(centre, "predicted", lon, lat),
            )
        )
        below.append(
            panel(
                f"Error with {noise}",
                f"At the hidden good readings. Typical error (RMSE) {rmse(miss):.2f} °C.",
                colour_scale("RdBu_r", -3, 3, "predicted minus observed, °C"),
                seen(check, miss, "error"),
            )
        )
    write_figure(
        HERE / "html/sst_student.html",
        "Gulf Stream surface temperature on 14 April 2018, with cloudy pixels left in",
        "A case where the Student-t does not help: it can reject a lone bad reading, but not a whole cold patch of cloud.",
        **SEA | {"columns": 3},
        panels=above + below,
    )


DRAW = {
    "hottest_gev": hottest,
    "wet_bernoulli": wet,
    "heavy_poisson": heavy,
    "faults_student": faults,
    "sst_gaussian": sea,
    "sst_student": doubtful,
}
if __name__ == "__main__":
    for one in sys.argv[1:] or DRAW:
        DRAW[one]()
