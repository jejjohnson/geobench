"""The figures of tutorial 26.2, from the saved numbers. Nothing is computed here."""

import numpy as np
from figuring import HERE, draw, fit, packed, thin
from fit_looks import CONFIG as LOOKS
from gas import CONFIG as LIGHT
from watch import CONFIG as WATCH

from geobench.tutorials.settings import read_settings


FIGURES = {
    "looks": "Six passes of a satellite",
    "noise": "Which passes are looks?",
    "misses": "How often a look misses a leak",
    "alarms": "Plumes where nothing leaks",
    "steps": "One record, six shares",
    "ridge": "What the counts can't tell apart",
    "fifteen": "Corrected, and still unsure",
    "trial": "Does it get back what we put in?",
}
CONFIG = read_settings(__file__)


def crops(f):
    """What changed around the well on the passes that the page shows."""
    (row, column), half = WATCH["source"], CONFIG["half"]
    with np.load(HERE / "fits/well.npz") as well:
        days, signals = list(well["days"]), well["signals"]
    out = []
    for day in CONFIG["passes"]:
        i = days.index(day)
        cut = signals[i, row - half : row + half, column - half : column + half]
        # in hundredths: a change of the ratio by so many %
        out.append(dict(i=i, map=packed(100 * cut, CONFIG["steps"])))
    return out


if __name__ == "__main__":
    f = fit("looks")
    draw(
        "clear_looks",
        "methane-clear-looks",
        FIGURES,
        dict(
            thin(
                {
                    k: f[k]
                    for k in (
                        "noise",
                        "reading",
                        "clouds",
                        "usable",
                        "line",
                        "planted",
                        "false",
                        "counts",
                        "chance",
                        "simple",
                        "well",
                        "trial",
                        "level",
                    )
                },
                4,
            ),
            crops=crops(f),
            days=f["days"],
            leaking=f["leaking"],
            look=f["look"],
            hit=f["hit"],
            eye=f["eye"],
            by_eye=f["by_eye"],
            clouds_wrong=f["clouds_wrong"],
            published=CONFIG["published"],
            source=WATCH["source"],
            pixel=LIGHT["pixel"],
            example=LOOKS["example"],
            worse=LOOKS["worse"],
            labels=[LOOKS["cloudy"], LOOKS["clear"]],
            full=CONFIG["full"],
            faint=CONFIG["faint"],
            alone=dict(
                chances=thin(f["alone"]["chances"], 3),
                fits=[thin(r, 3) for r in f["alone"]["fits"]],
            ),
        ),
    )
