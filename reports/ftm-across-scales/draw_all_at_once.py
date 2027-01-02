"""The figures of tutorial 30.4, from the saved numbers. Nothing is computed here."""

from drawing import HERE, draw, fit
from field import SIZE

from geobench.tutorials.digits import thin
from geobench.tutorials.settings import read_settings


FIGURES = {
    "ways": "Nine ways to get a total",
    "boxes": "Made boxes",
    "real": "The real box",
    "map": "Where the gas is",
    "factors": "Who reads high, who reads low?",
}


if __name__ == "__main__":
    draw(
        "all_at_once",
        "methane-all-at-once",
        FIGURES,
        thin(fit("joint"))
        | dict(
            box=SIZE.tolist(),
            factor=read_settings(HERE / "fit_joint.py")["real"]["factor"],
        ),
    )
