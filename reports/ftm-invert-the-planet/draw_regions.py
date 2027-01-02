"""The figures of tutorial 33.1, from the saved numbers. Nothing is computed here."""

from drawing import WORDS, draw, fit, packed

from geobench.tutorials.digits import thin


FIGURES = {
    "puffs": "A Tg of January, month by month",
    "known": "A world that we know",
    "real": "The sources of 2019",
    "kernel": "Who hears whom?",
    "trust": "How much do you trust a pixel?",
    "lumped": "Too few knobs",
}

AXIS = [570, 630]  # Tg


if __name__ == "__main__":
    f = fit("regions")
    keep = ("prior", "prior_sd", "found", "sd")
    table = lambda t: thin({k: t[k] for k in (*keep, "whole")})
    draw(
        "regions",
        "methane-regions",
        FIGURES,
        dict(
            puffs=dict(
                names=[[kind, WORDS[region]] for kind, region in f["puffs"]["names"]],
                maps=packed(f["puffs"]["maps"], 12.0),
                top=thin(f["reach"]["top"], 3),
            ),
            known=dict(
                table(f["known"]),
                truth=thin(f["known"]["truth"]),
                sum=thin(f["known"]["whole_truth"]),
            ),
            real={
                "both": table(f["real"]),
                "sat": table(f["alone"]["sat"]),
                "flasks": table(f["alone"]["flasks"]),
            },
            kernel=dict(kernel=thin(f["kernel"], 3), together=thin(f["together"], 3)),
            trust=thin(f["trust"]),
            lumped=dict(
                truth=thin(f["known"]["whole_truth"]),
                by_source=thin(f["known"]["truth"]),
                ways=thin(f["lumped"]),
                axis=AXIS,
                ticks=[580, 600, 620],
            ),
        ),
        f["sources"],
        f["map"],
    )
