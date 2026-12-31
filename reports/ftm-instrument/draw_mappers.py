"""The figures of tutorial 10.3, from the saved numbers of `fit_mappers.py`."""

import json
from pathlib import Path

from panels import draw, thin

from geobench.tutorials.settings import read_settings


HERE = Path(__file__).resolve().parent
CONFIG = read_settings(__file__)
FIGURES = {
    "same_leak": "One leak in six kinds of pixel",
    "rule": "One rule for the smallest leak, against what was published",
    "field": "A field without one large leak",
    "clock": "The chance to pass by while it leaks",
    "currencies": "What each satellite spends its light on",
    "basin": "How much of one basin each satellite would see",
    "who": "Who sees this leak?",
}

if __name__ == "__main__":
    fit = json.loads((HERE / "fits/mappers.json").read_text())
    keep = ("family", "pixel", "swath", "back", "fwhm", "precision", "limit", "free", "flies", "half", "there", "middle", "width", "basin", "field")
    draw(
        "who_sees_what",
        "methane-satellites",
        FIGURES,
        dict(
            satellites={k: {n: thin(v.get(n)) for n in keep} for k, v in fit["satellites"].items()},
            **{k: thin(fit[k]) for k in ("spread", "factor", "column", "ppb", "wind", "days", "clock", "clear", "calibrated", "curve", "gas", "edge", "made", "permian", "stubborn")},
            start=CONFIG,
        ),
    )
