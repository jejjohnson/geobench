"""The figures of tutorial 25.2, from the saved numbers. Nothing is computed here."""

from figuring import HERE, draw, fit, thin

from geobench.tutorials.settings import read_settings


FIT = read_settings(HERE / "fit_conditions.py")
CURVE = read_settings(HERE / "curves.py")
IMPLANTS = read_settings(HERE / "make_implants.py")
FIGURES = {
    "wind": "The line that tilts with the wind",
    "calm": "A curve from calm air, used in wind",
    "grounds": "The same leak over sixteen places",
    "one_number": "How many conditions do you need?",
    "suns": "The same ground under a lower Sun",
}


if __name__ == "__main__":
    f = fit("conditions")
    real, grounds = f["real"], f["grounds"]
    draw(
        "conditions",
        "methane-conditions",
        FIGURES,
        dict(
            usual=dict(wind=CURVE["wind"]),
            sun_wind=IMPLANTS["sun"]["wind"],
            limits=dict(calm=FIT["calm"], windy=FIT["windy"]),
            leak=FIT["leak"],
            ends=FIT["ends"],
            real=thin(
                {
                    n: {k: r[k] for k in ("rate", "wind", "seen", "ways", "calm")}
                    for n, r in real.items()
                },
                4,
            ),
            scenes=thin(sorted(grounds["scenes"], key=lambda s: s["half"]["best"]), 4),
            ways=thin(grounds["ways"], 4),
            example=thin(grounds["example"], 4),
            suns=thin(f["suns"], 4),
        ),
    )
