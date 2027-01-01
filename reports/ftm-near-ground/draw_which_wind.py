"""The figures of tutorial 2.3, from the saved numbers. Nothing is computed here."""

from drawing import HERE, draw, fit
from fit_winds import CONFIG as FIT

from geobench.tutorials.digits import thin
from geobench.tutorials.settings import read_settings


FIGURES = {
    "map": "One hour, ten airports, two models",
    "off": "The model's wind against the airport's",
    "follow": "A judge that the model has read",
    "gap": "A wind from some minutes earlier",
    "bar": "Does the bar hold?",
    "leak": "What the wind does to a leak",
    "helps": "What helps, and what doesn't",
    "many": "Many days at one place",
}

FETCHED = read_settings(HERE / "fetch_weather.py")


if __name__ == "__main__":
    f = fit("winds")
    draw(
        "which_wind",
        "methane-which-wind",
        FIGURES,
        dict(
            maps=thin(f["maps"]),
            models=thin(f["models"]),
            follow=thin(f["follow"]),
            gaps=thin(f["gaps"]),
            bars={
                n: {k: thin(v) for k, v in b.items() if k != "rules"}
                for n, b in f["bars"].items()
            },
            rate=FIT["leak"]["rate"],
            leaks=thin(f["leaks"]),
            helps=thin(f["helps"]),
            many=thin(f["many"]),
            weak=FIT["weak"],
            flat=FIT["flat"],
            ahead=FETCHED["hrrr"]["ahead"]["hours"],
        ),
    )
