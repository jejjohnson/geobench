"""The figures of tutorial 25.3, from the saved numbers. Nothing is computed here."""

import numpy as np
from figuring import HERE, bands, draw, fit, packed, photo, thin

from geobench.tutorials.settings import read_settings


CONFIG = read_settings(__file__)
FIT = read_settings(HERE / "fit_metered.py")
RULE = read_settings(HERE / "pictures.py")
CURVE = read_settings(HERE / "curves.py")
FIGURES = {
    "finds_only": "Lose the misses, lose the curve",
    "design": "Where should forty passes go?",
    "pictures": "Twelve days over the pad",
    "implants": "Our own leaks against the metered ones",
    "shift": "How far are ours from the real ones?",
}


if __name__ == "__main__":
    f = fit("metered")
    low, high, many = FIT["grid"]
    sown = f["implants"]
    days = [
        {
            k: p[k]
            for k in (
                "site",
                "day",
                "rate",
                "teams",
                "teams_saw",
                "strongest",
                "line",
                "seen",
                "clear",
            )
        }
        | dict(
            wind=p["wind"],
            map=packed(p["map"], 10.0),
            light=photo(p["light"]),
        )
        for p in f["passes"]
    ]
    draw(
        "metered",
        "methane-metered",
        FIGURES,
        dict(
            wind=CURVE["wind"],
            nothing=FIT["nothing"],
            near=RULE["near"],
            full=CONFIG["full"],
            finds=thin(f["finds_only"], 4),
            design=thin(f["design"], 4),
            passes=FIT["design"]["passes"],
            astray=FIT["design"]["astray"],
            days=thin(days, 4),
            grid=thin(10 ** np.linspace(low, high, many), 4),
            ours=bands(f["curves"]["both"]["curve"]),
            teams=bands(f["teams"]["curve"]),
            sown=dict(
                rate=sown["rate"],
                wind=sown["wind"],
                seen=sown["seen"],
            ),
            shift=thin({k: f["shift"][k] for k in ("factor", "tries", "density")}, 4),
            real=dict(passes=f["real"]["passes"]),
        ),
    )
