"""The figures of tutorial 21.1, from the saved numbers. Nothing is computed here."""

from drawing import draw, fit
from figures import packed

from geobench.tutorials.digits import thin


FIGURES = {
    "pixel": "One pixel, and three ideas of its light",
    "maps": "The light that is missing, and the light that a plume predicts",
    "handovers": "What a map loses, by the size of the leak",
    "scores": "Map or light, on 96 torn plumes",
    "blame": "What the leftovers say about a mistake",
}


if __name__ == "__main__":
    f = fit("one_fit")
    s = f["station"]
    draw(
        "one_fit",
        "methane-one-fit",
        FIGURES,
        dict(
            rate=f["rate"],
            leak=f["leak"],
            seen=packed(s["seen"]),
            channel=thin(s["channel"], 5),
            nm=thin(s["nm"], 5),
            ways=s["ways"],
            spots=s["spots"],
            spectra=thin(s["spectra"], 3),
            fits={
                n: dict(
                    rate=thin(v["rate"]),
                    picture=packed(v["picture"]),
                    spectra=thin(v["spectra"], 3),
                )
                for n, v in s["fits"].items()
            },
            sizes=f["sizes"],
            handovers=thin(f["handovers"]),
            torn=thin(f["torn"]),
            faults=thin(f["faults"], 3),
        ),
    )
