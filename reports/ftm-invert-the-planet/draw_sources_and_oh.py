"""The figures of tutorial 33.4, from the saved numbers. Nothing is computed here."""

from drawing import draw, fit, packed

from geobench.tutorials.digits import thin


FIGURES = {
    "twins": "Less OH, or more gas?",
    "belts": "Where the twins differ",
    "ridge": "The ridge",
    "known": "A world with five per cent less OH",
    "knob": "What a second gas would buy",
    "directions": "What can't be seen",
}


if __name__ == "__main__":
    f = fit("sources_and_oh")
    t = f["twins"]
    draw(
        "sources_and_oh",
        "methane-sources-and-oh",
        FIGURES,
        dict(
            twins=dict(
                maps=packed([t["oh"], t["sources"]], 40.0),
                globe=thin(t["globe"]),
                gas=thin(t["gas"]),
                less=thin(t["less"]),
            ),
            belts=dict(
                oh=thin(t["belts"]["oh"], 3), sources=thin(t["belts"]["sources"], 3)
            ),
            ridge=thin(f["ridge"]),
            prior=thin(f["prior"]),
            truth=thin(f["truth"]),
            known=thin(f["known"]),
            real=thin(f["real"]),
            knob=[thin(k) for k in f["knob"]],
            directions=thin(
                {
                    k: f["directions"][k]
                    for k in ("after", "before", "moves")
                },
                3,
            ),
        ),
        f["sources"],
        f["map"],
    )
