"""The figures of tutorial 35.1, from the saved numbers. Nothing is computed here."""

import numpy as np
from figuring import HERE, coarse, draw, fit, packed, photo, thin

from geobench.tutorials.settings import read_settings


FIGURES = {
    "finds": "Everything that the filter found",
    "light": "The light of the last find",
    "outline": "From a map to kilograms",
    "wind": "A rate for every wind",
    "bar": "One error bar, link by link",
    "exam": "Does the bar hold?",
}
CONFIG = read_settings(HERE / "fit_scene.py")
STEP = 3  # pixels in one of the large map


def shown():
    d = fit("scene")
    with np.load(HERE / "fits/scene.npz") as f:
        gas, grey = f["gas"].astype(float), f["grey"]
    for one in d["finds"]:
        one["gas"] = packed(one["gas"], 1.0)
        one["light"] = packed(one["light"], 1.0)
    for one in [d["leak"], *d["leak"]["lines"]]:
        one["mask"] = "".join(str(v) for row in one["mask"] for v in row)
    rows = np.array(d["exam"].pop("rows"))
    rows = rows[np.argsort(rows[:, 0])][:: len(rows) // 60]
    return thin(d, 4) | dict(
        step=STEP,
        least=CONFIG["share"],
        map=packed(coarse(gas, STEP), 1.0),
        photo=photo(coarse(grey, STEP)),
        tests=thin(rows.tolist(), 3),
    )


if __name__ == "__main__":
    draw("one_scene", "methane-one-scene", FIGURES, shown())
