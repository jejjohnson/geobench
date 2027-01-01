"""The figures of tutorial 13.5, from the saved numbers. Nothing is computed here."""

from figures import draw, fit, packed

from geobench.tutorials.digits import thin


FIGURES = {
    "rule": "The price of a reading",
    "mass": "What the price does to a leak's mass",
    "maps": "Four plumes of the desert, read with a price",
    "ground": "The same gas on dark and on bright ground",
}


if __name__ == "__main__":
    f = fit("sparse")
    ways = list(f["chance"])
    draw(
        "sparse",
        "methane-sparse",
        FIGURES,
        dict(
            noise=thin(f["noise"]),
            line=thin(f["clean"]["as it is"]["line"]),
            rates=thin(f["rates"]),
            mass=thin(f["mass"]),
            error=thin(f["error"]),
            clean=thin(f["clean"]),
            bright=thin([g["bright"] for g in f["ground"]]),
            gas=thin({w: [g[w]["gas"] for g in f["ground"]] for w in ways}),
            spread=thin({w: [g[w]["noise"] for g in f["ground"]] for w in ways}),
            maps={n: packed(m, 1.0) for n, m in f["maps"].items()},
        ),
    )
