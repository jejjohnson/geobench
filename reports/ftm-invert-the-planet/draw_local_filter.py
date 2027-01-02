"""The figures of tutorial 33.3, from the saved numbers. Nothing is computed here."""

from drawing import draw, fit, packed

from geobench.tutorials.digits import thin


FIGURES = {
    "ties": "Ties that aren't there",
    "sweep": "How many worlds, and how far may they look?",
    "lag": "How long to wait for late news",
    "change": "What the crowd asks of each box",
    "against": "The crowd against the closed answer",
}


if __name__ == "__main__":
    f = fit("local_filter")
    runs = f["runs"]
    part = lambda run: thin({k: run[k] for k in ("found", "months", "wet")})
    draw(
        "local_filter",
        "methane-local-filter",
        FIGURES,
        dict(
            ties=dict(
                maps=packed(list(f["ties"]["maps"].values()), 1.0),
                names=list(f["ties"]["maps"]),
                far=packed(f["ties"]["apart"]),
            ),
            sweep=[
                thin({k: v for k, v in s.items() if k != "example"}) for s in f["sweep"]
            ],
            sweepTop=12,
            exact=thin(f["exact"]),
            lag=thin(f["lag"]),
            change=packed(
                [runs[k][s]["map"] for s in ("real", "known") for k in runs], 3.0
            ),
            runs={
                k: dict(real=part(v["real"]), known=part(v["known"]), sd=thin(v["sd"]))
                for k, v in runs.items()
            },
            real=thin(f["real_sat"]),
            known=thin(f["known"]),
        ),
        f["sources"],
        f["map"],
    )
