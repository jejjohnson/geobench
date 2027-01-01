"""The figures of tutorial 20.3, from the saved numbers. Nothing is computed here."""

from drawing import draw, fit, reading

from geobench.tutorials.digits import thin


FIGURES = {
    "cloud": "Every leak that fits the picture",
    "noises": "Three ideas of what an error is",
    "check": "Could the model have made this picture?",
    "cover": "How often the bars hold",
    "roof": "A bright roof in the picture",
    "real": "Four published plumes",
}


if __name__ == "__main__":
    p, f = fit("picture"), fit("sample")
    blown = f["blowout"]
    draw(
        "posterior",
        "methane-posterior",
        FIGURES,
        dict(
            rate=f["rate"],
            wind=f["wind"],
            source=blown["source"],
            reading=reading(blown["reading"]),
            size=p["rule"]["size"],
            normal=thin(blown["normal"]),
            heavy=thin(blown["heavy"]),
            own=thin(blown["own"]),
            tau=thin(f["own"]),
            levels=f["levels"],
            cover=thin(f["cover"]),
            sampled=thin(
                {
                    n: {k: v for k, v in one.items() if k not in ("rates", "lines")}
                    for n, one in f["sampled"].items()
                }
            ),
            roof=thin({k: v for k, v in f["roof"].items() if k != "picture"})
            | dict(reading=reading(f["roof"]["picture"])),
            real=[
                thin({k: v for k, v in one.items() if k not in ("reading", "model")})
                | {k: reading(one[k]) for k in ("reading", "model")}
                for one in f["published"]
            ],
        ),
    )
