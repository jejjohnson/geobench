"""The figures of tutorial 5.3, from the saved numbers. Nothing is computed here."""

from drawing import draw, fit
from fit_count import CONFIG as COUNT
from particles import CONFIG as SHARED

from geobench.tutorials.digits import thin


FIGURES = {
    "crowd": "The same leak with few and many particles",
    "price": "The price of a small place",
    "size": "How wide should a box be?",
    "needs": "Three ways to count",
}


if __name__ == "__main__":
    f = fit("count")
    draw(
        "how_many_particles",
        "methane-how-many-particles",
        FIGURES,
        thin(
            dict(
                station=SHARED["station"],
                ppm=SHARED["ppm"],
                gusts=COUNT["gusts"],
                pixel=COUNT["pixel"],
                film=COUNT["film"],
                usual=COUNT["usual"],
                sizes=f["sizes"],
                targets=[
                    {k: t[k] for k in ("x", "scatter", "box", "bell", "tenth")}
                    for t in f["targets"]
                ],
            )
        ),
    )
