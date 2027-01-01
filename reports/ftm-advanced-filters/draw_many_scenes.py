"""The figures of tutorial 13.8, from the saved numbers. Nothing is computed here."""

from figures import draw, fit

from geobench.tutorials.digits import thin


FIGURES = {
    "grow": "More deserts in the archive",
    "own": "How many pixels of your own it takes",
    "stripes": "The detector's stripes don't stay",
}


if __name__ == "__main__":
    f = fit("many_scenes")
    draw(
        "many_scenes",
        "methane-many-scenes",
        FIGURES,
        dict(
            noise=thin(f["noise"]),
            counts=f["counts"],
            grow=thin(f["grow"]),
            archive=thin(f["archive"]),
            scenes=thin(f["scenes"]),
            own=f["own"],
            few=thin(f["few"]),
            order=f["order"],
            days=[str(d) for d in f["days"]],
            alike=thin(f["alike"]),
            stripes=thin(f["stripes"]),
        ),
    )
