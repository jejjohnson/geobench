"""The figures of tutorial 24.6, from the saved numbers. Nothing is computed here."""

import numpy as np
from drawing import draw, field, fit, gas
from field import CELLS, wrapped
from fit_winds import CONFIG

from geobench.tutorials.digits import thin
from geobench.tutorials.figures import pack


FIGURES = {
    "real": "How wrong is the wind of a weather model?",
    "members": "Twenty winds, twenty plumes",
    "together": "Errors that come in groups",
    "ways": "One wind, many winds, and weighing them",
    "count": "How many winds?",
}
WORDS = {
    "told": "inversion, one wind",
    "many": "inversion, many winds as an error",
    "again": "the same, with the leak's own size",
    "sure": "chances, one wind that we trust",
    "places": "chances, every wind weighed",
    "real": "inversion, if we knew the wind",
}
HOLDS = {
    "told": ("one wind", "f1"),
    "many": ("many winds", "f2"),
    "again": ("many winds, with the leak's own size", "f2"),
    "real": ("if we knew the wind", "f4"),
    "smooth_told": ("one wind, if plumes were smooth", "f1"),
    "smooth_many": ("many winds, if plumes were smooth", "f2"),
    "smooth_again": ("the same, with the leak's own size", "f2"),
    "smooth": ("known wind and smooth plumes", "f4"),
}
COLOURS = dict(told="f1", many="f2", again="f2", sure="f1", places="f3", real="f4")


if __name__ == "__main__":
    f = fit("winds")
    ways, s = f["ways"], f["shown"]
    row = lambda k, v, **more: dict(words=WORDS[k], value=v, colour=COLOURS[k], **more)
    degrees = lambda a: round(float(np.degrees(a)), 1)
    spread = np.array(s["std"]).reshape(CELLS, CELLS)[::-1]
    draw(
        "winds",
        "methane-many-winds",
        FIGURES,
        dict(
            field=field(),
            real=dict(
                speed=pack(np.clip(f["real"]["speed"], 0, 12), scale=100),
                off=pack(f["real"]["off"]),
                rows=thin(f["real"]["rows"], 3),
            ),
            pictures=CONFIG["pictures"],
            bands=f["bands"],
            right=thin([row(k, ways[k]["right"]) for k in WORDS]),
            held=thin(
                [
                    dict(
                        words=w,
                        value=ways[k]["held"],
                        colour=c,
                        ratio=ways[k]["ratio"][1],
                    )
                    for k, (w, c) in HOLDS.items()
                ]
            ),
            by=thin(
                [
                    dict(words=WORDS[k], y=ways[k]["by"], colour=COLOURS[k])
                    for k in ("told", "many", "places")
                ]
            ),
            counts=CONFIG["counts"],
            close=round(CONFIG["close"]),
            nearest=thin(f["nearest"]),
            cell=int(spread.argmax()),
            shown=dict(
                place=s["place"],
                rate=round(s["rate"]),
                seen=gas(s["seen"]),
                told=degrees(s["told"][0]),
                off=degrees(wrapped(s["told"][0] - s["turn"])),
                turns=[degrees(t) for t in s["turns"]],
                winds=thin(s["winds"], 3),
            ),
        ),
    )
