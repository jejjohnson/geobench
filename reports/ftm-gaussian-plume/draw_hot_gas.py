"""The figures of tutorial 3.3, from the saved numbers. Nothing is computed here."""

from drawing import draw, fit
from fit_rise import CONFIG as RISE

from geobench.tutorials.digits import thin


FIGURES = {
    "push": "Three gases that rise",
    "slice": "One slice, and Briggs' rule",
    "year": "A year of flares and lids",
    "nose": "The same methane, with and without the flame",
    "wind": "The wind up there",
}


if __name__ == "__main__":
    f = fit("rise")
    draw(
        "hot_gas",
        "methane-hot-gas",
        FIGURES,
        thin(
            {
                **{k: f[k] for k in ("gases", "curves", "smells", "year")},
                **{k: f[k] for k in ("highest", "stability", "burns")},
                "curve": f["curves"]["x"],
                "rule": RISE["final"],
                "wind": RISE["wind"],
                "rate": RISE["rate"],
                "burnt": RISE["gases"]["flare"]["burnt"],
                "megawatts": RISE["gases"]["exhaust"]["megawatts"],
            }
        ),
    )
