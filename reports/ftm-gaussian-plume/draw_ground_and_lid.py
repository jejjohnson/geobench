"""The figures of tutorial 3.2, from the saved numbers. Nothing is computed here."""

from drawing import draw, fit

from geobench.tutorials.digits import thin


FIGURES = {
    "mirror": "Two mirrors",
    "widths": "How wide and how tall, letter by letter",
    "floor": "Is it a bell with height?",
    "score": "The strongest gas, measured and said",
    "byletter": "Which letters work",
    "lid": "How far until the lid matters",
}


if __name__ == "__main__":
    f = fit("ground")
    draw(
        "ground_and_lid",
        "methane-ground-and-lid",
        FIGURES,
        thin(
            {
                **{
                    k: f[k] for k in ("arcs", "far", "curves", "rows", "all", "letters")
                },
                **{k: f[k] for k in ("by_arc", "lid")},
                "vertical": {
                    k: f["vertical"][k] for k in ("z", "mean", "likely", "count")
                },
            }
        ),
    )
