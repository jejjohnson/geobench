"""The figures of tutorial 29.3, from the saved numbers. Nothing is computed here."""

import numpy as np
from drawing import draw, fit
from wide import CONFIG, STEP

from geobench.tutorials.digits import thin


FIGURES = {
    "air": "One look and a year",
    "quick": "The quick formula",
    "answer": "Where the gas comes from",
    "alone": "Each look on its own",
    "worlds": "Basins with a known answer",
    "choices": "What if we had chosen otherwise?",
    "season": "Through the year",
}


if __name__ == "__main__":
    f = fit("wide")
    south, north, west, east = CONFIG["looks"]["box"]
    top, left = CONFIG["grid"]["box"][1], CONFIG["grid"]["box"][2]
    rows = slice(round((top - north) / STEP), round((top - south) / STEP))
    columns = slice(round((west - left) / STEP), round((east - left) / STEP))

    def cut(m):
        return [r[columns] for r in m[rows]]

    worlds = f["worlds"]
    few = np.arange(0, worlds["count"], 3)
    draw(
        "wide_pixels",
        "methane-wide-pixels",
        FIGURES,
        thin(
            f
            | dict(
                maps=dict(
                    north=north,
                    west=west,
                    step=STEP,
                    rows=rows.stop - rows.start,
                    columns=columns.stop - columns.start,
                    new_mexico=CONFIG["regions"]["new_mexico"],
                    permian=CONFIG["regions"]["permian"],
                    **{k: cut(f["maps"][k]) for k in ("mean", "answer", "prior")},
                    one=cut(f["one"]["seen"]),
                ),
                one={k: v for k, v in f["one"].items() if k not in ("seen", "model")},
                worlds=worlds
                | {
                    k: worlds[k]
                    | dict(
                        truth=np.array(worlds[k]["truth"])[few],
                        back=np.array(worlds[k]["back"])[few],
                    )
                    for k in ("new_mexico", "permian")
                },
                unit=CONFIG["ppb"],
            )
        ),
    )
