"""The figures of tutorial 26.5, from the saved numbers. Nothing is computed here."""

import numpy as np
from figuring import HERE, draw, fit, packed, thin
from fit_fools import CONFIG as FIT
from read_field import log_ratios, looks
from watch import CONFIG as WATCH

from geobench.tutorials.settings import read_settings


FIGURES = {
    "again": "Three sites that fool the detector",
    "counts": "How often is a site called a plume?",
    "mirror": "Plumes, and plumes turned inside out",
    "compass": "Which way do they point?",
    "judge": "Who is a leak, and who is a fool?",
    "kinds": "Which leaks are found?",
    "honest": "Does 80 % mean 80 %?",
}
CONFIG = read_settings(__file__)


def films():
    """What changed at some sites on a part of the days, and what the detector said."""
    logs, names, around = log_ratios()
    with np.load(HERE / "fits/field.npz") as f:
        at, read, pad = f["at"], f["read"], f["pad"]
    (noise, look), half = looks(read, pad), CONFIG["half"]
    days = np.flatnonzero(look)[:: CONFIG["every"]]
    out = []
    for site in CONFIG["sites"]:
        row, column = at[site]
        cut = np.s_[row - half : row + half, column - half : column + half]
        shots = []
        for i in days:
            s = logs[i] - np.median(logs[around[i]], 0)
            change = 100 * (s[cut] - np.median(s))
            shots.append(
                dict(
                    day=names[i].split("_")[2],
                    map=packed(change, CONFIG["steps"]),
                    plume=bool(read[0, i, site] > FIELD["line"] * noise[i]),
                    mirror=bool(read[1, i, site] > FIELD["line"] * noise[i]),
                )
            )
        out.append(dict(site=site, shots=shots))
    return out


FIELD = read_settings(HERE / "read_field.py")


if __name__ == "__main__":
    f = fit("fools")
    draw(
        "fools_back",
        "methane-fools-back",
        FIGURES,
        dict(
            thin(
                {
                    k: f[k]
                    for k in (
                        "looks",
                        "pads",
                        "line",
                        "alpha",
                        "at_pads",
                        "mirror_at_pads",
                        "mirror_at_empties",
                        "agree",
                        "expected",
                        "methods",
                        "real_ways",
                    )
                },
                4,
            ),
            hits=f["hits"],
            sites=f["sites"],
            see=thin(f["planted"]["see"], 3),
            kinds=f["planted"]["kinds"],
            planted=f["planted"]["count"],
            films=films(),
            full=CONFIG["full"],
            grow=FIT["grow"],
            surest=FIT["surest"],
            directions=WATCH["plume"]["directions"],
        ),
    )
