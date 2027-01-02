"""The numbers of tutorial 1.2: one plume in every unit, the weight of a ppm m through a
year, and leaks from a stove to a blowout."""

import sys

import numpy as np
import pandas as pd
from chain import AIR, HERE, HOUR, PPM_M, REPORTS, STATION, save
from plumax.gauss_plume import simulate_plume
from units import (
    AIR_COLUMN,
    CONFIG as UNITS,
    column_to_ppb,
    density,
    weight,
)

from geobench.tutorials.settings import read_settings


sys.path += [str(REPORTS / f"ftm-{name}") for name in ("near-ground", "instrument")]

from fit_winds import CONFIG as WINDS
from satellites import SATELLITES, in_pixel, smallest, width
from weather import model


CONFIG = read_settings(__file__)
RELEASE = read_settings(REPORTS / "ftm-instrument/fit_mappers.py")["release"]


def a_year():
    """What a ppm m weighs at each airport and hour of 2024, over the value at sea level
    and 15 °C."""
    rows = []
    for place in WINDS["airports"]:
        era = model("era5", place)
        rows.append(
            dict(
                place=place,
                temperature=era["temperature"],
                pressure=era["pressure"],
                over=weight(era["pressure"], era["temperature"]) * 1e-6 / PPM_M,
            )
        )
    every = {
        k: np.concatenate([r[k] for r in rows])
        for k in ("temperature", "pressure", "over")
    }
    ends = [int(np.argmin(every["over"])), int(np.argmax(every["over"]))]
    return dict(
        count=len(every["over"]),
        over=np.quantile(every["over"], CONFIG["parts"]),
        pressure=np.median(every["pressure"]),
        temperature=np.quantile(every["temperature"], CONFIG["parts"]),
        ends=[{k: v[i] for k, v in every.items()} for i in ends],
        # how much the weight would move if only one of the two did
        by={
            k: np.quantile(
                weight(
                    *(
                        every[n] if n == k else np.median(every[n])
                        for n in ("pressure", "temperature")
                    )
                ),
                CONFIG["parts"],
            )
            / weight(np.median(every["pressure"]), np.median(every["temperature"]))
            for k in ("pressure", "temperature")
        },
    )


def middles(side):
    """Places across a pixel, m from its middle."""
    count = CONFIG["grid"]["inside"]
    return ((np.arange(count) + 0.5) / count - 0.5) * side


def views():
    """One plume at some distances: what a nose, a beam from above and a pixel read."""
    rows, air = (
        [],
        density(AIR["temperature"] - UNITS["kelvin"]),
    )  # kg of methane in a m3 of pure gas
    grid, up = CONFIG["grid"], CONFIG["nose"]
    half = max(width(name) for name in CONFIG["sky"]) / 2
    for way in CONFIG["distances"]:
        made = simulate_plume(
            STATION["rate"] / HOUR,
            (0.0, 0.0, STATION["height"]),
            STATION["wind"],
            270.0,
            STATION["letter"],
            (way, way + 1.0, 2),
            (-half, half, grid["across"]),
            (0.0, grid["top"], grid["layers"]),
        )
        line = made.isel(x=0).sel(y=0.0, method="nearest")
        across = made.column_concentration.isel(x=0)
        rows.append(
            dict(
                way=way,
                nose=float(line.concentration.interp(z=up)) / air * 1e6,
                column=float(line.column_concentration) / PPM_M,
                whole=float(column_to_ppb(float(line.column_concentration))),
                # pixels with the plume through their middle
                pixels={
                    name: float(
                        column_to_ppb(
                            float(across.interp(y=middles(width(name))).mean())
                        )
                    )
                    for name in CONFIG["sky"]
                },
            )
        )
    pixels = {
        name: dict(
            side=width(name),
            ppb=column_to_ppb(in_pixel(STATION["rate"], STATION["wind"], width(name))),
        )
        for name in CONFIG["sky"]
    }
    return dict(rows=rows, pixels=pixels)


def to_kgh(one):
    """An amount in the unit of its source, as kg/h of methane."""
    foot = density(CONFIG["volumes"]["standard cubic foot"]) * UNITS["foot"] ** 3
    year = CONFIG["days"] * 24
    times = {
        "mg/h": 1e-6,
        "kg/h": 1.0,
        "t/h": 1e3,
        "kg/year": 1 / year,
        "t/year": 1e3 / year,
        "scf/h": foot * CONFIG["methane_in_gas"],
    }
    return one["amount"] * times[one["unit"]]


def limits():
    """The smallest leak that is seen half of the time, kg/h, from the good end of a
    satellite's noise to the bad one, by the rule of 10.3."""
    return {
        name: [
            float(smallest(p, STATION["wind"], width(name), RELEASE["z50"]))
            for p in SATELLITES[name]["precision"]
        ]
        for name in CONFIG["sky"]
    }


def meter():
    """The gas of Stanford's meter: kg/h over standard cubic feet an hour, and so the
    share of the gas that is methane."""
    d = pd.read_csv(HERE / "data/tests.csv")
    foot = density(CONFIG["volumes"]["standard cubic foot"]) * UNITS["foot"] ** 3
    share = (d.rate / d.meter / foot).to_numpy()
    return dict(
        count=len(share), share=np.median(share), ends=[share.min(), share.max()]
    )


if __name__ == "__main__":
    volumes = {k: density(t) for k, t in CONFIG["volumes"].items()}
    volumes["standard cubic foot"] *= UNITS["foot"] ** 3
    save(
        "units",
        dict(
            unit=PPM_M,
            air=AIR_COLUMN,
            background=UNITS["ground"] * 1e9 / column_to_ppb(1.0),
            one_ppm_m=column_to_ppb(PPM_M),
            volumes=volumes,
            year=a_year(),
            views=views(),
            ladder=[one | dict(rate=to_kgh(one)) for one in CONFIG["ladder"]],
            limits=limits(),
            meter=meter(),
            warming=CONFIG["warming"],
            carbon=CONFIG["carbon"]["carbon"] / CONFIG["carbon"]["methane"],
            short_ton=CONFIG["short_ton"],
        ),
    )
