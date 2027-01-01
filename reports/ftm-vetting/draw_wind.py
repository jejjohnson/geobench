"""The figures of tutorial 18.6, from the saved numbers. Nothing is computed here."""

from drawing import bits, draw, fit, packed

from geobench.tutorials.digits import thin


FIGURES = {
    "cone": "A cone from the source along the wind",
    "compass": "Where the plumes point, against the wind",
    "axis": "The long axis of plumes and of false finds",
    "clouds": "Two clouds without a source",
}


if __name__ == "__main__":
    f = fit("wind")
    scenes = ("desert", "sindh", "yamal")
    keep = (
        "name",
        "others",
        "to",
        "std",
        "speed",
        "points",
        "off",
        "axis_off",
        "pixels",
    )
    draw(
        "wind",
        FIGURES,
        dict(
            shown={
                k: dict(
                    map=packed(v["map"], 50),
                    outline=bits(v["outline"]),
                    source=v["source"],
                    cones={h: bits(c) for h, c in v["cones"].items()},
                )
                for k, v in f["shown"].items()
            },
            plumes={
                s: [
                    thin({k: p[k] for k in keep}, 3) | dict(inside=thin(p["inside"], 3))
                    for p in f[s]["plumes"]
                ]
                for s in scenes
            },
            rest={
                s: [thin([r["off"], r["pixels"]], 3) for r in f[s]["rest"]]
                for s in scenes
            },
            pieces={
                s: [thin([r["off"], r["pixels"]], 3) for r in f[s]["pieces"]]
                for s in scenes
            },
            clouds=[
                dict(at=c["at"], sources=thin(c["sources"], 3)) for c in f["clouds"]
            ],
        ),
    )
