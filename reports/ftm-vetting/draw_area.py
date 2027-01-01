"""The figures of tutorial 18.7, from the saved numbers. Nothing is computed here."""

from drawing import draw, fit, packed

from geobench.tutorials.digits import thin


FIGURES = {
    "slide": "The largest piece above a rising line",
    "ranking": "How often a scene with a leak ranks higher",
    "scenes": "Twenty-three scenes by their score",
}


if __name__ == "__main__":
    f = fit("area")
    draw(
        "area",
        FIGURES,
        dict(
            sizes=f["sizes"],
            rates=thin(f["rates"]),
            lines=thin(f["lines"]),
            slides={
                w: dict(
                    map=packed(v["map"], 100),
                    largest=v["largest"],
                    scores=thin(v["scores"]),
                )
                for w, v in f["slides"].items()
            },
            ranking=thin(f["ranking"]),
            scenes=[
                dict(
                    name=r["name"],
                    plumes=r["plumes"],
                    pixel=thin(r["pixel"]),
                    full=thin(r["full"]),
                    empty=thin(r["empty"]),
                )
                for r in f["scenes"]
            ],
        ),
    )
