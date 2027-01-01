"""The figures of tutorial 13.7, from the saved numbers. Nothing is computed here."""

from figures import draw, fit

from geobench.tutorials.digits import thin


FIGURES = {
    "prints": "Five fingerprints that share a window",
    "mixed": "A second gas in the plume",
    "real": "What the real plumes read",
}


if __name__ == "__main__":
    f = fit("several_gases")
    draw(
        "several_gases",
        "methane-several-gases",
        FIGURES,
        dict(
            nm=thin(f["nm"], 5),
            targets=thin(dict(zip(f["gases"], f["targets"], strict=True))),
            table=thin(f["table"]),
            weights=thin(f["weights"]["single"]),
            flare=thin(f["flare"]["amounts"]),
            real=thin(f["real"]),
            made=thin(f["made"]),
        ),
    )
