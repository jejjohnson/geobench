"""The figures of tutorial 25.4, from the saved numbers. Nothing is computed here."""

from figuring import HERE, draw, fit, thin

from geobench.tutorials.settings import read_settings


FIGURES = {
    "two_looks": "Two looks, and the luck that they share",
    "eyes": "Two eyes on one plane",
    "readers": "Nine pictures, four or five readers",
    "clouds": "Two satellites under one sky",
    "looks": "Does one more look help?",
    "fleet": "A month over the compressor station",
}
CONFIG = read_settings(__file__)
FIT = read_settings(HERE / "fit_least.py")
CURVE = read_settings(HERE / "curves.py")


if __name__ == "__main__":
    f = fit("least")
    station = f["station"]
    draw(
        "at_least_one",
        "methane-at-least-one",
        FIGURES,
        dict(
            pair=CONFIG["pair"],
            differ=thin(f["eyes"]["differ"], 4),
            eyes={k: f["eyes"][k] for k in ("near", "rho")},
            near=FIT["near"],
            pictures=thin(f["teams"]["pictures"], 4),
            clouds=thin(f["clouds"], 4),
            station=thin(
                {k: station[k] for k in ("chance", "looks", "sure", "unsure", "clear")},
                4,
            ),
            at=FIT["station"],
            fleet=thin(f["fleet"], 4),
            month=CONFIG["month"],
            taken=CONFIG["taken"],
            usual=CURVE["wind"],
        ),
    )
