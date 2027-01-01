"""The figures of tutorial 20.5, from the saved numbers. Nothing is computed here."""

from drawing import draw, fit, reading

from geobench.tutorials.digits import thin


FIGURES = {
    "clouds": "One picture, three answers",
    "learn": "How long it takes to learn",
    "held": "Does the bar keep its promise?",
    "ranks": "Where the truth falls",
    "race": "How far off, and how long it takes",
    "told": "When the wind is wrong for everyone",
    "beyond": "Leaks larger than any it has seen",
    "real": "Four published plumes",
}


if __name__ == "__main__":
    f = fit("amortised")
    draw(
        "amortised",
        "methane-amortised",
        FIGURES,
        dict(
            rate=f["rate"],
            wind=f["wind"],
            levels=f["levels"],
            of=thin(
                {
                    n: {k: v for k, v in one.items() if k != "middle"}
                    for n, one in f["of"].items()
                }
            ),
            winds=thin(f["winds"]),
            given=thin(f["given"]),
            station=thin({k: v for k, v in f["station"].items() if k != "reading"}),
            reading=reading(f["station"]["reading"]),
            seconds=thin(f["seconds"]),
            fits=thin(
                {
                    p["name"]: p["likely"] + [p["half"]]
                    for p in fit("sample")["published"]
                }
            ),
            leans=thin(f["leans"]),
            beyond=thin(f["beyond"]),
            published=thin(f["published"]),
            paths=[
                dict(kind=p["kind"], seed=p["seed"], path=thin(p["path"]))
                for p in fit("networks")
            ],
        ),
    )
