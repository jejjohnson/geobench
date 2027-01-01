"""The figures of tutorial 19.2, from the saved numbers. Nothing is computed here."""

from drawing import LENGTHS, draw, fit, flat, reading

from geobench.tutorials.digits import thin


FIGURES = {
    "sofar": "The mass grows with the distance",
    "length": "One mask, three lengths",
    "ensemble": "400 plumes, one wind, three answers",
    "published": "Twelve published plumes, weighed again",
}


if __name__ == "__main__":
    f, picture = fit("mass"), fit("mask")["station"]
    draw(
        "mass_enhancement",
        "methane-mass-enhancement",
        FIGURES,
        dict(
            wind=f["wind"],
            rate=f["rate"],
            distance=thin(f["distance"]),
            mine=thin(f["mine"]),
            middle=thin(f["middle"]),
            low=thin(f["low"]),
            high=thin(f["high"]),
            reading=reading(picture["reading"]),
            source=picture["source"],
            mask=flat(f["outline"]),
            ends=f["ends"],
            station=thin(f["station"]),
            lengths={
                k: thin([f["lengths"][n][k] for n in LENGTHS])
                for k in ("plain", "calm", "windy")
            },
            published=thin(f["published"]),
        ),
    )
