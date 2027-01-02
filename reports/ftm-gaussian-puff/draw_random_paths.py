"""The figures of tutorial 4.3, from the saved numbers. Nothing is computed here."""

import numpy as np
from drawing import HERE, draw, fit, reading
from fit_paths import BURST, CONFIG as PATHS
from puffs import CONFIG as SHARED

from geobench.tutorials.digits import thin


FIGURES = {
    "gust": "How long a gust lasts",
    "walks": "One puff, many ways",
    "stray": "How far the plume's middle swings",
    "share": "Who shares a gust?",
    "judged": "Put to real plumes",
    "average": "How many pictures make a plume?",
    "lumps": "How uneven is the gas along the plume?",
}


if __name__ == "__main__":
    f = fit("paths")
    with np.load(HERE / "fits/pictures.npz") as file:
        pictures = {k: file[k] * SHARED["ppm_m"] for k in file.files}
    rows, columns = pictures["eddies"].shape[1:]
    middle = int(BURST["source"][0])
    half = PATHS["made"]["rows"]
    strip = slice(middle - half, middle + half + 1)
    maps = {}
    for k in ("eddies", "shared", "own"):
        maps |= {f"{k}{n}": reading(g[strip]) for n, g in enumerate(pictures[k])}
        maps[f"{k}m"] = reading(pictures[f"{k}_mean"][strip])
    draw(
        "random_paths",
        "methane-random-paths",
        FIGURES,
        dict(
            maps=maps,
            shown=PATHS["made"]["shown"],
            full=PATHS["made"]["full"],
            rows=2 * half + 1,
            columns=columns,
            size=BURST["size"],
            start=BURST["source"][1],
            memory=thin(f["memory"]),
            wind=PATHS["made"]["wind"],
            keeps=f["keeps"],
            x=f["x"],
            law=thin(f["law"]),
            default=f["default"],
            ways=thin(f["ways"]),
            plumes=f["plumes"],
            learned=thin(f["learned"]),
            ahead=thin(f["ahead"]),
            clumps=thin(f["clumps"]),
            counts=f["counts"],
            tries=PATHS["mean"]["tries"],
        ),
    )
