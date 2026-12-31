"""The figures of tutorial 9.1, from the saved numbers. Nothing is computed here."""

from figures import draw, fit

from geobench.tutorials.digits import thin


FIGURES = {
    "pillar": "A pillar of air, cut into layers of equal weight",
    "voices": "The same methane, heard at every altitude",
    "way_down": "What is left of the light on its way down",
    "enough": "How many layers are enough",
}


if __name__ == "__main__":
    f = fit("layers")
    high = 36  # of the 49 layers, up to 55 km: above them there are 0.004 g of methane
    draw(
        "layers",
        "methane-layers",
        FIGURES,
        dict(
            thin(
                {
                    k: f[k]
                    for k in (
                        "z",
                        "dz",
                        "p",
                        "t",
                        "grams",
                        "lost",
                        "counts",
                        "names",
                        "down",
                    )
                }
            ),
            nu=[round(v, 2) for v in f["nu"]],
            k=thin(f["k"][:high], 3),
            tau=thin(f["tau"], 3),
            slab=thin(f["close"]["slab"]),
        ),
    )
