"""The figures of tutorial 2.1, from the saved numbers. Only the table behind the sliders
is computed here, with the same law as the fits."""

import numpy as np
from drawing import HERE, draw, fit
from fit_profile import CONFIG as FIT
from weather import scales

from geobench.tutorials.digits import thin
from geobench.tutorials.settings import read_settings


FIGURES = {
    "day": "A day of wind, at three heights",
    "law": "The wind with height",
    "check": "Does the law hold?",
    "balloons": "The wind above, morning and evening",
    "plume": "The wind that a plume feels",
}
CONFIG = read_settings(__file__)


def solved():
    """The friction velocity and the inverse Obukhov length on the steps of the sliders."""
    rule = FIT["plume"]
    wind, flux = np.meshgrid(CONFIG["winds"], CONFIG["fluxes"])
    out = []
    for name, z0 in CONFIG["grounds"].items():
        star, inverse = scales(wind, flux, rule["temperature"], rule["pressure"], z0)
        out.append(dict(name=name, z0=z0, star=thin(star, 4), inverse=thin(inverse, 5)))
    return out


if __name__ == "__main__":
    f = fit("profile")
    draw(
        "wind_profile",
        "methane-wind-profile",
        FIGURES,
        dict(
            day=thin(f["day"], 4),
            solved=dict(
                winds=CONFIG["winds"], fluxes=CONFIG["fluxes"], grounds=solved()
            ),
            hardly=f["hardly"],
            groups=thin(f["groups"], 4),
            balloons=thin(f["balloons"], 4),
            plume=f["plume"]
            | dict(airs=FIT["plume"]["airs"])
            | {k: thin(f["plume"][k]) for k in FIT["plume"]["airs"]},
        ),
    )
