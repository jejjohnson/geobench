"""The figures of tutorial 34.3, from the saved numbers. Nothing is computed here."""

import numpy as np
from drawing import draw, fit, packed
from fit_stack import CONFIG as STACK
from stack import ACROSS, ALONG, CONFIG as GRID

from geobench.tutorials.digits import thin


FIGURES = {
    "turning": "Turn the days, then average",
    "noise": "What more days buy",
    "sites": "Eight places with a leak",
}


def map_of(m):
    """A picture with the wind to the right, or with north on top."""
    return packed(np.nan_to_num(np.array(m, float)).T[::-1])


if __name__ == "__main__":
    f = fit("stack")
    q = f["quiet"]
    maps = {"ours": {k: map_of(f["shown"][k]) for k in ("turned", "north")}}
    maps |= {
        n: {k: map_of(s[k]) for k in ("turned", "north")} for n, s in f["sites"].items()
    }
    days = {"ours": f["shown"]["days"]} | {n: s["days"] for n, s in f["sites"].items()}
    draw(
        "stack_the_days",
        "methane-stack-the-days",
        FIGURES,
        dict(
            maps=maps,
            days=days,
            shown=STACK["tons"],
            cell=GRID["cell"],
            source=[int(np.argmin(np.abs(ALONG))), int(np.argmin(np.abs(ACROSS)))],
            noise=thin(dict(days=STACK["days"], raw=q["raw"], net=q["net"])),
            sites=[
                dict(
                    words=n,
                    half=s["said"],
                    likely=[
                        s["said"] - 1.645 * s["doubt"],
                        s["said"] + 1.645 * s["doubt"],
                    ],
                )
                for n, s in f["sites"].items()
            ],
        ),
    )
