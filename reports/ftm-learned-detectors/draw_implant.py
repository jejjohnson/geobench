"""The figures of tutorial 16.1, from the saved numbers. Nothing is computed here."""

from drawing import draw, fit, packed, photo

from geobench.tutorials.digits import thin


FIGURES = {
    "put": "One leak, put into the desert",
    "quiz": "Which one is real?",
    "found": "How often a leak is found, by its size and shape",
    "counts": "How many leaks a good curve needs",
    "checks": "The published plumes against the curve",
}


if __name__ == "__main__":
    f = fit("implant")
    draw(
        "implant",
        "methane-implant",
        FIGURES,
        dict(
            rates=thin(f["rates"]),
            views={
                r: thin({k: v[k] for k in ("found", "above", "most")})
                | dict(map=packed(v["map"]), dimmer=thin(1 - min(v["dimmer"])))
                for r, v in f["views"].items()
            },
            before=packed(f["before"]),
            ground=photo(f["ground"]),
            shape=packed(f["shape"], 1000),
            quiz=[
                dict(name=q["name"], rate=thin(q["rate"], 3))
                | dict(real=packed(q["real"]), fake=packed(q["fake"]))
                for q in f["quiz"]
            ],
            forms={
                n: {
                    k: thin({i: c[i] for i in ("half", "share")})
                    for k, c in v.items()
                }
                for n, v in f["forms"].items()
            },
            counts=thin(f["counts"]),
            curves={
                n: thin(f["forms"][n]["10"]["curve"]) for n in ("ragged", "published")
            },
            checks=[
                thin({k: c[k] for k in ("name", "rate", "alike", "found")})
                for c in f["checks"]
            ],
        ),
    )
