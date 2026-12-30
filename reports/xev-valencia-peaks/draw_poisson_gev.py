"""The figures of tutorial 5.4, from the saved fits. Nothing is fitted here.

pixi run dvc repro reports/xev-valencia-peaks/dvc.yaml:draw_poisson_gev
"""

import json

from figures import draw, record
from peaks import HERE, YEARS

from geobench.tutorials.figures import rounded


FIGURES = {
    "plane": "Every storm is a point",
    "moves": "Which numbers move with the line?",
    "ways": "What each kind of record says",
    "blocks": "The same law, in blocks of another length",
}


if __name__ == "__main__":
    fit = json.loads((HERE / "fits/poisson_gev.json").read_text())
    draw(
        "poisson_gev",
        "xev_poisson_gev.md",
        "valencia-poisson-gev",
        FIGURES,
        dict(
            record=record(),
            place=fit["place"],
            years=YEARS,
            half=fit["half"],
            maxima=rounded(fit["maxima"], 1),
            periods=rounded(fit["periods"], 3),
            ways={
                k: dict(
                    level=rounded(v["level"], 1),
                    curve=[rounded(r, 1) for r in v["curve"]],
                )
                for k, v in fit["ways"].items()
            },
            middle=[
                round(fit["ways"]["points"][k][0], 3)
                for k in ("location", "scale", "shape")
            ],
            moved=[
                dict(
                    line=m["line"],
                    many=m["many"],
                    **{
                        k: rounded(m[k], 3)
                        for k in ("location", "scale", "shape", "sigma")
                    },
                )
                for m in fit["moved"]
            ],
            kept={k: rounded(v, 4) for k, v in fit["kept"].items()},
        ),
    )
