"""The figures of tutorial 12.2, from the saved numbers. Nothing is computed here."""

from figures import HERE, draw, fit

from geobench.tutorials.digits import thin
from geobench.tutorials.settings import read_settings


FIGURES = {
    "print": "Methane's fingerprint in 56 channels",
    "seen": "The fingerprint that the satellite saw",
    "strong": "Strong plumes read too small",
    "bright": "The same gas over bright and dark ground",
}


if __name__ == "__main__":
    f = fit("target")
    settings = read_settings(HERE / "fit_target.py")
    keys = ("angles", "suns", "path", "amounts", "bright", "seen")
    draw(
        "target",
        "methane-target",
        FIGURES,
        dict(
            thin({k: f[k] for k in keys}),
            nm=thin(f["nm"], 6),
            curves=thin({k: f["curves"][k] for k in ("light", "log", "10000")}),
            gas=settings["bright"]["amount"],
        ),
    )
