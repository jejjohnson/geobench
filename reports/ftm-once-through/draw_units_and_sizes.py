"""The figures of tutorial 1.2, from the saved numbers. Nothing is computed here."""

from chain import AIR, STATION
from drawing import draw, fit
from fit_units import CONFIG
from units import CONFIG as UNITS

from geobench.tutorials.digits import thin


FIGURES = {
    "convert": "One leak for seven people",
    "sights": "One plume, three ways to look at it",
    "weigh": "What does a ppm m weigh?",
    "ladder": "From a stove to a blowout",
    "traps": "Mix-ups multiply",
}


if __name__ == "__main__":
    f = fit("units")
    year = f["year"]
    middle = [
        year["temperature"][CONFIG["parts"].index(0.5)] - UNITS["kelvin"],
        year["pressure"] / 100,
    ]
    draw(
        "units_and_sizes",
        "methane-units-and-sizes",
        FIGURES,
        thin(
            f
            | dict(
                year=dict(over=year["over"], middle=middle),
                near=dict(
                    pressure=AIR["pressure"] / 100, temperature=AIR["temperature"]
                ),
                wind=STATION["wind"],
                days=CONFIG["days"],
                ground_ppb=UNITS["ground"] * 1e9,
            )
        ),
    )
