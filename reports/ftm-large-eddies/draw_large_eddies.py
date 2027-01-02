"""The figures of tutorial 6.3, from the saved numbers. Nothing is computed here."""

import numpy as np
from drawing import HERE, draw, fit, reading
from fit_eddies import CONFIG as EDDIES
from grid import CONFIG as SHARED
from make_eddies import CONFIG as RUN

from geobench.tutorials.digits import thin


FIGURES = {
    "sky": "The air on a warm afternoon",
    "pictures": "A burst pipeline, minute by minute",
    "heights": "How strong the swirls are",
    "sizes": "Swirls of every size",
    "widths": "How wide the plume is",
    "few": "How many pictures make a mean",
}


if __name__ == "__main__":
    f, ppm = fit("eddies"), SHARED["ppm"]
    with np.load(HERE / "fits/eddies_maps.npz") as file:
        maps = dict(file)
    cubes = EDDIES["cubes"]
    small = lambda m: np.rint(np.asarray(m, float) * 10).astype(int).tolist()  # 0.1 m/s
    runs = {}
    for name in cubes:
        r = f[name]
        below = np.array(r["high"]) <= RUN["box"]["high"] * (1 - RUN["air"]["calm"])
        runs[name] = {k: thin(np.array(r[k])[below], 3) for k in ("high", "ww", "law")} | dict(
            lid=r["lid"], star=thin(r["star"]), length=thin(r["length"]), power=thin(r["power"], 3),
            widths=thin(r["widths"], 3), waves=thin(r["waves"], 3), few=thin(r["few"]),
            side=small(maps[f"side_{name}"][::-1]), plan=[small(m) for m in maps[f"plan_{name}"]],
        )
    finest = cubes[-1]
    draw(
        "large_eddies",
        "methane-large-eddies",
        FIGURES,
        dict(
            run={k: RUN[k] for k in ("air", "box", "gas", "lid")},
            rows=EDDIES["rows"],
            runs=runs,
            pictures=[reading(m * ppm) for m in maps[f"pictures_{finest}"]],
            mean=reading(maps[f"mean_{finest}"] * ppm),
            stand_in=thin(f["stand_in"], 3),
            letters={k: v for k, v in f["briggs"].items()},
            real=thin(f["real"], 3),
        ),
    )
