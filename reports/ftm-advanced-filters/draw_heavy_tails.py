"""The figures of tutorial 13.6, from the saved numbers. Nothing is computed here."""

from figures import draw, fit

from geobench.tutorials.digits import thin


FIGURES = {
    "tail": "How often a clean pixel is far away",
    "border": "Three borders between ground and gas",
    "found": "The leak that each detector finds",
}


if __name__ == "__main__":
    f = fit("heavy_tails")
    names = {
        "the light": "filter on the light",
        "its logarithm": "filter on the logarithm",
        "two clusters": "two kinds of ground",
        "the angle": "the angle (ACE)",
        **{n: f"fat tails, ν = {n[2:]}" for n in f["chance"] if n.startswith("t ")},
    }
    middle = str(f["falses"][1])
    draw(
        "heavy_tails",
        "methane-heavy-tails",
        FIGURES,
        dict(
            bands=f["bands"],
            clean=f["clean"],
            weight=thin(f["weight"]),
            distance=thin(f["distance"]),
            dots=thin(f["dots"]),
            falses=f["falses"],
            line={n: thin(c[middle]["line"]) for n, c in f["chance"].items()},
            rows={
                str(k): thin(
                    [
                        dict(words=w, half=f["chance"][n][str(k)]["half"])
                        | dict(likely=f["chance"][n][str(k)]["likely"])
                        for n, w in names.items()
                    ]
                )
                for k in f["falses"]
            },
        ),
    )
