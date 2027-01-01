"""The figures of tutorial 18.3, from the saved numbers. Nothing is computed here."""

from drawing import draw, fit

from geobench.tutorials.digits import thin


FIGURES = {
    "test": "One ratio, its smooth curve and its gas",
    "dip": "How much gas fits best",
    "kinds": "The misfit of every candidate",
    "pairs": "Pairs that look alike, and pairs by lot",
}


if __name__ == "__main__":
    f = fit("ratio")
    draw(
        "ratio",
        FIGURES,
        dict(
            grid=thin(f["grid"]),
            shown={
                w: dict(
                    nm=thin(v["nm"], 5),
                    ratio=thin(v["ratio"], 5),
                    pixels=v["pixels"],
                    pairs=v["pairs"],
                    degrees={
                        d: thin({k: r[k] for k in ("curve", "gas")}, 5)
                        | thin({k: r[k] for k in ("delta", "misfit", "left")}, 4)
                        for d, r in v["degrees"].items()
                    },
                )
                for w, v in f["shown"].items()
            },
            pairs=thin(f["pairs"], 3),
            rates=[round(rate) for rate in f["rates"]],
            zoo={
                s: [
                    [r["kind"], round(r["rate"]), r["name"], round(r["found"])]
                    + [thin(r["misfit"][d], 3) for d in ("2", "4", "7", "10")]
                    for r in v
                ]
                for s, v in f["zoo"].items()
            },
        ),
    )
