"""The figures of tutorial 15.1, from the saved numbers. Nothing is computed here."""

from drawing import HERE, draw, fit

from geobench.tutorials.digits import thin
from geobench.tutorials.settings import read_settings


FIGURES = {
    "opinions": "A guess, a measurement, and the compromise",
    "walk": "Three steps to a strong plume",
    "honest": "Sixty pixels with the same plume",
    "smear": "Gas in one layer, and where the answer puts it",
}


if __name__ == "__main__":
    f = fit("optimal_estimation")
    rule = read_settings(HERE / "fit_optimal_estimation.py")
    guess = str(rule["layers"]["guess"]["width"])
    instruments = f["layers"]["instruments"]
    draw(
        "optimal_estimation",
        "methane-optimal-estimation",
        FIGURES,
        dict(
            thin({k: f[k] for k in ("tight", "steps", "honest")}),
            nm=thin(f["nm"], 6),
            plume=rule["honest"]["plume"],
            pixels=rule["honest"]["pixels"],
            shown=thin(f["shown"]),
            layers=dict(
                edges=f["layers"]["edges"],
                **{
                    name: thin(
                        {k: one[guess][k] for k in ("kernel", "column", "freedom")}
                    )
                    for name, one in instruments.items()
                },
            ),
        ),
    )
