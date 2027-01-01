"""The figures of tutorial 20.1, from the saved numbers. Nothing is computed here."""

from drawing import draw, fit, reading

from geobench.tutorials.digits import thin


FIGURES = {
    "hand": "Fit the plume by hand",
    "starts": "Where the fit ends depends on where it starts",
    "bends": "A straight plume and one with bends",
    "scores": "The fit beside the mass in a mask",
}


if __name__ == "__main__":
    f = fit("picture")
    shown = lambda one: (
        thin({k: v for k, v in one.items() if k != "picture"})
        | dict(picture=reading(one["picture"]))
    )
    draw(
        "fit_plume",
        "methane-fit-plume",
        FIGURES,
        dict(
            rate=f["rate"],
            wind=f["wind"],
            source=f["source"],
            reading=reading(f["reading"]),
            rule=f["rule"],
            guess=thin(f["guess"]),
            straight=shown(f["straight"]),
            bent=shown(f["bent"]),
            starts=thin(f["starts"]),
            scores=thin(f["scores"]),
        ),
    )
