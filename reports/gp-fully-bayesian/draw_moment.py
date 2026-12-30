"""The figures of the Moment page, from the saved fits: 149 stations in Spain. Nothing is fitted here.

pixi run dvc repro reports/gp-fully-bayesian/dvc.yaml:moment
"""

import numpy as np
import pandas as pd
from figures import (
    HERE,
    REPORTS,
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
    spread,
)


PAGE = "moment"
STATIONS = pd.read_csv(REPORTS / "gp-likelihood-toys/targets.csv")
GRID = np.load(HERE / "data/spain_8km.npz")
EAST, NORTH = STATIONS["east_km"].to_numpy(), STATIONS["north_km"].to_numpy()
WRONG = (
    STATIONS["station"] == "SPE00156270"
).to_numpy()  # its 8 March 2016 is really 3 August

# degrees from kilometres, so that the pointer can say where it is: a polynomial through the stations
POWERS = [(i, j) for i in range(5) for j in range(5 - i)]
TERMS = np.stack(
    [((EAST + 200) / 500) ** i * ((NORTH - 4400) / 500) ** j for i, j in POWERS], -1
)
PLACE = {
    k: np.linalg.lstsq(TERMS, STATIONS[c], rcond=None)[0].tolist()
    for k, c in (("lon", "longitude"), ("lat", "latitude"))
}
SPAIN = dict(
    kind="maps",
    box=[-815, 395, 3895, 4890],
    cut=True,
    outline=GRID["outline"],
    columns=2,
    poly=dict(powers=POWERS, **PLACE),
)


def field(values, name):
    """A map of the cells inside Spain."""
    return dict(
        kind="field",
        values=past_border(values, GRID["inside"]),
        x=GRID["east_km"][[0, -1]].tolist(),
        y=GRID["north_km"][[0, -1]].tolist(),
        name=name,
    )


def dots(column):
    values = STATIONS[column].to_numpy(float)
    keep = np.isfinite(values)
    labels = [f"{int(h):,} m high" for h in STATIONS["height_m"][keep]]
    return dict(
        kind="dots",
        x=EAST[keep],
        y=NORTH[keep],
        values=values[keep],
        size=3.4,
        name="observed",
        labels=labels,
        edge=True,
    )


def maps():
    mean, wet, heavy, day, hottest = (
        fit(f"moment/map_{k}") for k in ("mean", "wet", "heavy", "day", "gev")
    )
    ring = dict(
        kind="rings",
        x=EAST[WRONG].tolist(),
        y=NORTH[WRONG].tolist(),
        name="wrong date",
        labels=["the reading with the wrong date"],
    )
    pull = either_way(14, "°C, compared with the reading left out")
    save(
        PAGE,
        "sp-data",
        "The readings at 149 stations in Spain",
        SPAIN
        | dict(
            panels=[
                panel(
                    "Mean daytime high, 2010 to 2019",
                    dots("mean_high_c"),
                    scale=heat(5, 26),
                ),
                panel(
                    "Rain on 25 April 2017",
                    dots("wet_day"),
                    scale=rain(0, 1, "1 = rain, 0 = dry"),
                ),
                panel(
                    "Days of heavy rain in 2017",
                    dots("heavy_rain_days"),
                    scale=rain(0, 26, "days"),
                ),
                panel(
                    "Daytime high on 8 March 2016",
                    dots("one_day_high_c"),
                    ring,
                    scale=heat(-5, 25),
                ),
            ]
        ),
    )
    save(
        PAGE,
        "sp-mean",
        "The mean daytime high, averaged over NUTS draws of the kernel's settings",
        SPAIN
        | dict(
            panels=[
                panel(
                    "Predicted mean high",
                    field(mean["nuts_mean"], "predicted"),
                    dots("mean_high_c"),
                    scale=heat(5, 26),
                ),
                panel(
                    "How unsure it is (one standard deviation)",
                    field(mean["nuts_sd"], "standard deviation"),
                    scale=spread(2.8, "°C"),
                ),
                panel(
                    "Share of that variance from the kernels disagreeing",
                    field(100 * mean["nuts_share"], "% of the variance"),
                    scale=spread(26, "%", "neither"),
                ),
            ]
        ),
    )
    save(
        PAGE,
        "sp-rain",
        "Rain or not, and days of heavy rain",
        SPAIN
        | dict(
            panels=[
                panel(
                    "Chance of rain on 25 April 2017",
                    field(wet["nuts_mean"], "predicted"),
                    dots("wet_day"),
                    scale=rain(0, 1, "chance"),
                ),
                panel(
                    "Days of heavy rain in 2017",
                    field(heavy["nuts_mean"], "predicted"),
                    dots("heavy_rain_days"),
                    scale=rain(0, 20, "days", "max"),
                ),
            ]
        ),
    )
    save(
        PAGE,
        "sp-pull",
        "What one reading with a wrong date does to the map",
        SPAIN
        | dict(
            box=[-95, 245, 4590, 4800],
            panels=[
                panel(
                    "Gaussian noise, the Pyrenees",
                    field(day["left"] - day["removed"], "warmer"),
                    ring,
                    scale=pull,
                ),
                panel(
                    "Student-t noise, the Pyrenees",
                    field(day["student"] - day["removed"], "warmer"),
                    ring,
                    scale=pull,
                ),
            ],
        ),
    )
    save(
        PAGE,
        "sp-hot",
        "The hottest reading at each station",
        SPAIN
        | dict(
            panels=[
                panel(
                    "The hottest reading at each station",
                    dots("hottest_c"),
                    scale=heat(18, 48),
                ),
                panel(
                    "The mean of the fitted law",
                    field(hottest["fr_mean"], "predicted"),
                    scale=heat(18, 48),
                ),
            ]
        ),
    )


def charts():
    """Row 0 of a posterior is the lengthscale in 100 km, row 1 the variance, one column per draw."""
    mean, wet, joint, heavy, hottest = (
        fit(f"moment/post_{k}") for k in ("mean", "rain", "joint", "heavy", "gev")
    )
    km = np.arange(20, 701, 8.0)

    def curve(draws):
        return [int(v) for v in rounded(1e5 * density(100 * draws[0], km))]

    def ellipse(draws):
        logs = np.log(draws[:2])
        return dict(
            m=logs.mean(1).round(3).tolist(),
            L=np.linalg.cholesky(np.cov(logs)).round(3).tolist(),
        )

    numbers = dict(
        x0=20, dx=8,
        mean=dict(mf=curve(mean["mf"]), fr=curve(mean["fr"]), nuts=curve(mean["nuts"]), ml2=float(100 * mean["ml2"][0]), map=float(100 * mean["map"][0])),
        rain=dict(fr=curve(wet["fr"]), lap=curve(wet["nuts"]), joint=curve(joint["joint"]), ml2=float(100 * wet["ml2"][0, 0])),
        all=dict(mean=curve(mean["nuts"]), rain=curve(wet["nuts"]), heavy=curve(heavy["nuts"]), hot=curve(hottest["fr"])),
        pts=np.round(np.log(mean["nuts"][:2, ::10]).T, 2).tolist(), g_mf=ellipse(mean["mf"]), g_fr=ellipse(mean["fr"]),
    )  # fmt: skip
    methods = "Blue: mean-field VI. Green: full-rank VI. Purple: NUTS."
    save_chart(
        PAGE,
        "p-mean",
        "Lengthscale of the mean highs",
        dict(Q=numbers),
        f"{methods} Orange line: ML-II. Dashed: MAP.",
    )
    save_chart(
        PAGE,
        "p-pair",
        "Lengthscale and variance together",
        dict(Q=numbers),
        "Purple: NUTS draws. Ellipses: 95 % of mean-field VI (blue) and full-rank VI (green).",
    )
    save_chart(
        PAGE,
        "p-corr",
        "How alike two places are, by distance",
        dict(Q=numbers),
        "One thin line per draw of the lengthscale; the thick one is the median. Dashed: distances between stations.",
    )
    save_chart(
        PAGE,
        "p-rain",
        "Lengthscale of the rain",
        dict(Q=numbers),
        "Green: Laplace evidence, full-rank VI. Blue: Laplace evidence, NUTS. Purple: joint NUTS. Orange line: ML-II.",
    )
    save_chart(
        PAGE,
        "p-all",
        "Lengthscales of four targets",
        dict(Q=numbers),
        "Orange: mean highs. Blue: rain or not. Green: heavy-rain days. Purple: hottest reading.",
    )


if __name__ == "__main__":
    maps()
    charts()
