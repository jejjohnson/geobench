"""The figures of tutorial 18.8, from the saved numbers. Nothing is computed here."""

from drawing import draw, fit

from geobench.tutorials.digits import thin


FIGURES = {
    "against": "The forest against single numbers",
    "sample": "What the forest says about each candidate",
    "matters": "What the forest looks at",
    "optimism": "The same forest, asked in four ways",
}


if __name__ == "__main__":
    f = fit("forest")
    draw(
        "forest",
        FIGURES,
        dict(
            results=thin(f["results"], 3),
            again=thin(f["again"], 3),
            matters=thin(f["matters"], 3),
            matters_std=thin(f["matters_std"], 2),
            within=thin(f["within"]),
            bag=thin(f["bag"]),
            left=thin(f["left"], 3),
            counts=dict(learn=f["learn"], test=f["test"]),
            sample=[
                [
                    s["scene"],
                    s["kind"],
                    s["pixels"],
                    thin(s["top"], 3),
                    thin(s["score"], 2),
                ]
                for s in f["sample"]
            ],
        ),
    )
