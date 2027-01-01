"""The figures of tutorial 15.2, from the saved numbers. Nothing is computed here."""

from drawing import crop, draw, fit

from geobench.tutorials.digits import thin


FIGURES = {
    "dial": "The same map under a guess",
    "twins": "The ground in the noise, or in the state",
    "steps": "One step, two steps",
    "duel": "The filter and the full retrieval",
    "few": "How many pixels the filter needs",
}


if __name__ == "__main__":
    f = fit("flat_prior")
    draw(
        "flat_prior",
        "methane-flat-prior",
        FIGURES,
        dict(
            thin({k: f[k] for k in ("sigma", "amounts", "both", "masses", "few")}),
            clean=f["clean"],
            steps=thin(f["steps"], 5),
            twins=thin(
                [{k: t[k] for k in ("patterns", "noise", "flat")} for t in f["twins"]]
            ),
            crop=crop(f["maps"], f["published"]),
        ),
    )
