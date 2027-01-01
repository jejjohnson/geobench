"""The figures of tutorial 18.4, from the saved numbers. Nothing is computed here."""

from drawing import draw, fit

from geobench.tutorials.digits import thin


FIGURES = {
    "copies": "Copies of one candidate over its scene",
    "honest": "Is the p-value honest?",
    "passes": "What a p-value of 5 % lets through",
    "fewer": "How many copies do you need?",
}
SCENES = ("desert", "city", "farmland")


if __name__ == "__main__":
    f = {s: fit(f"null_{s}") for s in SCENES}
    draw(
        "null",
        FIGURES,
        dict(
            shapes={s: f[s]["shape"] for s in SCENES},
            shown={
                w: dict(
                    scene=s,
                    at=thin(v["at"]),
                    pixels=v["pixels"],
                    misfit=thin(v["misfit"], 3),
                    p=thin(v["p"], 3),
                    copies=[
                        [round(c[0]), round(c[1]), thin(c[2], 3)] for c in v["copies"]
                    ],
                )
                for s in SCENES
                for w, v in f[s]["shown"].items()
            },
            chosen={s: thin([c[1] for c in f[s]["chosen"]], 3) for s in SCENES},
            rates=thin(f["desert"]["rates"]),
            table={
                s: [
                    [r["kind"], round(r["rate"]), thin(r["misfit"], 3), thin(r["p"], 3)]
                    + [thin(r["chosen"], 3), thin(list(r["fewer"].values()), 3)]
                    for r in f[s]["table"]
                ]
                for s in SCENES
            },
            fewer=list(f["desert"]["table"][0]["fewer"]),
        ),
    )
