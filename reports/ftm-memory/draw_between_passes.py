"""The figures of tutorial 27.6, from the saved numbers. Nothing is computed here."""

from figuring import draw, fit, thin
from fit_between import CONFIG as FIT


FIGURES = {
    "curve": "A landfill between its passes",
    "ahead": "How fast a look gets old",
    "memory": "How long does it remember?",
    "few": "A year from a few passes",
}


if __name__ == "__main__":
    f = fit("between")
    c, every = f["curve"], FIT["shown"]
    f["curve"] = {
        k: [r[::every] for r in v] if k == "some" else v[::every] for k, v in c.items()
    }
    del f["rivals"]["rows"]
    draw("between_passes", "methane-between-passes", FIGURES, thin(f, 4))
