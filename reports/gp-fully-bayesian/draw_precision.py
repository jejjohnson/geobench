"""The figures of the Precision page, from the saved fits: the Gulf Stream and the United States.

    pixi run dvc repro reports/gp-fully-bayesian/dvc.yaml:precision

`sst`, `wet`: the whole box. `sstw`, `wetw`: a window of it, small enough for NUTS. Nothing is fitted here.
"""

import numpy as np
import pandas as pd
from figures import (
    REPORTS,
    chance,
    co2_figure,
    density,
    either_way,
    fit,
    heat,
    panel,
    past_border,
    rain,
    rounded,
    save,
    save_chart,
    saved_fits,
    spread,
)
from geobench.figures.interactive import read_figure


PAGE = "precision"
TOYS = REPORTS / "gp-precision-toys"
toys = saved_fits("gp-precision-toys")
US = np.load(TOYS / "data/us_grid.npz")
LAND = US["is_land"]


def one_kernel(name):
    """GeoBench's own fit, with one best kernel."""
    return toys.load(TOYS / f"fits/{name}.all.0.npz")


def sea():
    theirs = read_figure(TOYS / "html/sst_gaussian.html")
    degrees = {k: theirs[k] for k in ("kind", "box", "aspect", "axes")}
    given = theirs["panels"][0]["layers"][0]
    table = pd.read_csv(TOYS / "data/sst_clearest_pass.csv.gz")
    # the pixels are a regular grid both in kilometres and in degrees
    east, north = (
        np.polyfit(table["east_km"], table["column"], 1),
        np.polyfit(table["north_km"], table["row"], 1),
    )
    (west, east_end), (south, north_end) = given["x"], given["y"]

    def lon(km):
        return float(west + np.polyval(east, km) * (east_end - west) / 239)

    def lat(km):  # row 0 is the north
        return float(north_end - np.polyval(north, km) * (north_end - south) / 239)

    good = table[table["quality"] >= 4]
    pixels = np.full((240, 240), np.nan)
    pixels[239 - good["row"], good["column"]] = good["sst_c"]
    window = dict(kind="box", edges=[lon(-100), lon(200), lat(0), lat(300)])
    seen = dict(
        kind="field",
        values=pixels,
        x=given["x"],
        y=given["y"],
        name="observed",
        cells=True,
    )
    save(
        PAGE,
        "sea-data",
        "Gulf Stream surface temperature, 25 May 2018",
        degrees
        | dict(
            columns=1,
            width="30rem",
            panels=[
                panel(
                    "Sea surface temperature, 25 May 2018",
                    seen,
                    window,
                    scale=heat(7, 27),
                ),
            ],
        ),
        "The empty cells are cloud, or pixels that the quality check rejected.",
    )

    inla = fit("precision/sst_ccd")
    (nx, ny), (left, bottom) = inla["shape"], inla["corner"]
    place = dict(
        kind="field",
        x=[lon(left), lon(left + 10 * (nx - 1))],
        y=[lat(bottom), lat(bottom + 10 * (ny - 1))],
    )
    mean, sd = (inla[k].reshape(nx, ny).T for k in ("mean", "sd"))
    save(
        PAGE,
        "sea-map",
        "The sea without its clouds, averaged over 15 kernels by INLA",
        degrees
        | dict(
            columns=2,
            panels=[
                panel(
                    "Predicted temperature",
                    place | dict(values=mean + inla["centre"], name="predicted"),
                    scale=heat(7, 27),
                ),
                panel(
                    "How unsure it is (one standard deviation)",
                    place | dict(values=sd, name="standard deviation"),
                    scale=spread(3, "°C"),
                ),
            ],
        ),
    )


def on_land(values, land, step=1):
    """A map of the land cells, on GeoBench's grid or on every `step`-th cell of it."""
    east, north = US["east_km"][::step], US["north_km"][::step]
    return dict(
        kind="field",
        values=past_border(values, land),
        x=east[[0, -1]].tolist(),
        y=north[[0, -1]].tolist(),
    )


def country():
    names = ("wet_bernoulli", "heavy_poisson", "hottest_gev", "faults_student")
    theirs = {name: read_figure(TOYS / f"html/{name}.html") for name in names}
    base = {
        k: theirs["wet_bernoulli"][k]
        for k in ("kind", "box", "cut", "albers", "outline")
    }

    def readings(name, title, *extra, **scale):
        shown = theirs[name]["panels"][0]
        dots = {k: v for k, v in shown["layers"][0].items() if k != "labels"}
        return panel(
            title, dots, *shown["layers"][1:], *extra, scale=shown["scale"] | scale
        )

    def predicted(name, title, *layers):
        shown = theirs[name]["panels"][1]
        return panel(title, *(layers or shown["layers"]), scale=shown["scale"])

    window = dict(kind="box", edges=[-1200, -300, -700, 200])
    save(
        PAGE,
        "us-data",
        "Four sets of readings over the United States",
        base
        | dict(
            columns=2,
            panels=[
                readings(
                    "wet_bernoulli",
                    "Rain on 23 May 2017",
                    window,
                    unit="1 = rain, 0 = dry",
                ),
                readings("heavy_poisson", "Days with 50 mm of rain or more, 2017"),
                readings("hottest_gev", "Hottest reading of 2017"),
                readings("faults_student", "Daytime high on 15 January 2017"),
            ],
        ),
    )

    # the chance of rain, averaged over the field's spread by Gauss-Hermite and over the 33 kernels by weight
    fields = fit("precision/wetmap")
    wet = np.average(chance(fields["m"], fields["v"], 30), axis=0, weights=fields["w"])
    shown = on_land(wet, LAND[::2, ::2], 2) | dict(name="predicted")
    save(
        PAGE,
        "wet-map",
        "Chance of rain on 23 May 2017, averaged over 33 kernels by INLA",
        base
        | dict(
            columns=1,
            width="40rem",
            panels=[
                predicted("wet_bernoulli", "Chance of rain", shown),
            ],
        ),
    )

    heavy, student, gaussian = (
        one_kernel(k) for k in ("heavy_poisson", "faults_student", "faults_gaussian")
    )
    east, north = np.meshgrid(US["east_km"], US["north_km"])
    mean, sd = toys.predict_latent(heavy, np.stack([east[LAND], north[LAND]], 1))
    days = on_land(np.exp(mean + sd**2 / 2), LAND) | dict(name="predicted")
    gap = on_land(gaussian["map_mean"] - student["map_mean"], LAND) | dict(
        name="Gaussian minus Student-t"
    )
    failed = theirs["faults_student"]["panels"][0]["layers"][1]
    save(
        PAGE,
        "us-maps",
        "Three other likelihoods over the United States, each at its best kernel",
        base
        | dict(
            columns=2,
            panels=[
                predicted(
                    "heavy_poisson", "Expected days with 50 mm or more (Poisson)", days
                ),
                predicted("hottest_gev", "Hottest reading of 2017 (GEV)"),
                predicted("faults_student", "High of 15 January 2017 (Student-t)"),
                panel(
                    "What Gaussian noise does to that map",
                    gap,
                    failed,
                    scale=either_way(5, "°C"),
                ),
            ],
        ),
    )


LETTERS = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789-_"


def one_row():
    """The middle row of Q and of its inverse, for 31 by 31 cells of 10 km and a range of 80 km."""
    q = toys.matern(
        dict(spacing_km=10.0, shape=np.array([31, 31])), np.array([80.0, 1.0])
    ).toarray()
    middle = 31 * 15 + 15
    covariance, row = np.linalg.inv(q)[middle], q[middle]
    steps = np.clip(np.round(63 * covariance / covariance[middle]), 0, 63).astype(int)
    entries = [
        [int(i // 31), int(i % 31), round(float(row[i] / row[middle]), 3)]
        for i in np.flatnonzero(np.abs(row) > 1e-12)
    ]
    return dict(cov=dict(lo=0, hi=1, s="".join(LETTERS[k] for k in steps)), q=entries)


def charts():
    km = np.arange(0, 801, 8.0)
    km[0] = 1

    def curve(name):
        return [
            int(v)
            for v in rounded(1e5 * density(fit(f"precision/{name}")["range"], km))
        ]

    def inla_curve(name):
        """A normal in log(range) with a width on each side, through INLA's 2.5, 50 and 97.5 % points."""
        low, middle, high = np.log(
            fit(f"precision/{name}")["hp_field.range_sigma"][2:5, 0]
        )
        below, above = (middle - low) / 1.96, (high - middle) / 1.96
        u = np.log(km)
        shape = np.exp(-0.5 * ((u - middle) / np.where(u < middle, below, above)) ** 2)
        return [
            int(v)
            for v in rounded(
                1e5 * shape * 2 / (np.sqrt(2 * np.pi) * (below + above)) / km
            )
        ]

    def pairs(name, every):
        draws = fit(f"precision/{name}")
        return np.round(
            np.stack([draws["range"], draws["sigma"]], 1)[::every][:240], 2
        ).tolist()

    settings, record = fit("precision/sstw_ccd"), fit("precision/co2")
    weights = record["w"]
    mean = weights @ record["mu"]
    variance = weights @ (record["var"] + record["mu"] ** 2) - mean**2
    forecast = dict(
        y=record["yte"],
        m=mean,
        sd=np.sqrt(variance),
        eb=record["eb"],
        ebsd=np.sqrt(record["ebv"]),
    )
    q = dict(
        dx=8,
        sstw={k: curve(f"sstw_{k}") for k in ("mf", "fr", "nuts")} | dict(inla=inla_curve("sstw_grid")),
        wetw={k: curve(f"wetw_{k}") for k in ("mf", "fr", "nuts", "joint")} | dict(inla=inla_curve("wetw_auto")),
        pairs=dict(mf=pairs("sstw_mf", 16), fr=pairs("sstw_fr", 16), nuts=pairs("sstw_nuts", 3)),
        ccd=[[round(float(t[0]), 1), round(float(t[1]), 2), round(float(w), 3)] for t, w in zip(settings["theta"], settings["w"])],
        co2={k: np.round(v[::3], 1).tolist() for k, v in forecast.items()},
    )  # fmt: skip
    numbers = dict(D=dict(row=one_row()), Q=q)
    methods = "Blue: mean-field VI. Green: full-rank VI. Purple: NUTS. Orange: INLA."
    save_chart(PAGE, "r-cov", "One row of the covariance", numbers)
    save_chart(PAGE, "r-q", "The same row of the precision", numbers)
    save_chart(PAGE, "p-sea", "Range of the sea temperature", numbers, methods)
    save_chart(
        PAGE,
        "p-pair",
        "Range and field size together",
        numbers,
        f"{methods[:-14]} Circles: the settings INLA tried.",
    )
    save_chart(
        PAGE, "p-rain", "Range of the rain", numbers, f"{methods} Grey: joint NUTS."
    )
    save_chart(
        PAGE,
        "p-co2",
        "Error of the CO₂ forecast",
        numbers,
        "Purple: averaged over the settings. Orange: the best settings. Bands: 90 %.",
    )


if __name__ == "__main__":
    sea()
    country()
    save(
        PAGE,
        "co2",
        "Monthly CO₂ at Mauna Loa",
        co2_figure("Mauna Loa monthly CO₂", "the 15 years to forecast", 1.6),
    )
    charts()
