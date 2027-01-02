"""The figures of tutorial 30.5, from the saved numbers. Nothing is computed here."""

from drawing import HERE, draw, fit

from geobench.tutorials.digits import thin
from geobench.tutorials.settings import read_settings


FIGURES = {
    "afternoon": "One afternoon, three ways",
    "handing": "When to hand over",
    "widths": "How wide is a puff?",
    "rates": "The rate from one picture",
}


if __name__ == "__main__":
    f, c = fit("nested"), read_settings(HERE / "fit_nested.py")
    shown = ("truth", "0", str(c["best"]))
    draw(
        "plume_in_a_cell",
        "methane-plume-in-a-cell",
        FIGURES,
        thin(f | dict(maps={k: f["maps"][k] for k in shown}), 3)
        | dict(best=c["best"], leak=c["leak_rate"]),
    )
