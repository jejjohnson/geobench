"""The figures of tutorial 24.1, from the saved numbers. Nothing is computed here."""

import numpy as np
from air import CELL, CONFIG as AIR
from drawing import draw, field, fit, packed
from field import NOISE
from fit_footprint import CONFIG

from geobench.tutorials.digits import thin
from geobench.tutorials.figures import pack


FIGURES = {
    "film": "Ninety particles that run backwards",
    "pixel": "The ground that a pixel listens to",
    "noise": "How many particles it takes",
    "both": "Forwards and backwards",
    "mast": "A mast and a satellite",
    "torn": "One plume, many plumes, one footprint",
}
UNIT = 1e6 * 1000 / 3600  # mg m-2 for 1,000 kg/h, from kg m-2 for 1 kg/s


if __name__ == "__main__":
    f = fit("footprint")
    film = np.array(f["film"])
    # 2.5 km to each side of the wind, or less if the footprint is narrower; the torn
    # plumes start one cell earlier
    wide = round(min(2500.0, AIR["aside"]) / CELL)
    crop = lambda m: m[:, m.shape[1] // 2 - wide : m.shape[1] // 2 + wide] * UNIT
    strip = lambda k: crop(np.squeeze(np.array(f[k])))
    torn = lambda k: crop(np.array(f["torn"][k]).T[1:]) / CONFIG["wind"]
    maps = dict(
        full=strip("full"), forward=strip("forward"), mean=torn("mean"), one=torn("one")
    )
    size = min(len(m) for m in maps.values()) // 2 * 2
    half = lambda m: m[:size].reshape(size // 2, 2, wide, 2).mean((1, 3))
    small = {k: half(m).T for k, m in maps.items()}
    middle = lambda m: m[:, wide - 1 : wide + 1].mean(1)
    errors = np.array(f["noise"])
    share = lambda k: (np.cumsum(f[k]) / np.sum(f[k])).tolist()
    along = {k: middle(maps[k]) for k in ("full", "forward")}
    at = round(2000 / CELL)
    near = slice(at - 3, at + 4)
    draw(
        "footprint",
        "methane-footprint",
        FIGURES,
        dict(
            field=field(),
            noise=round(NOISE * 1e6),
            low=AIR["near_ground"],
            film=dict(
                x=pack(np.clip(film[:, :, 0], -32000, 32000)),
                z=pack(film[:, :, 1]),
                frames=film.shape[0],
                count=film.shape[1],
            ),
            counts=CONFIG["counts"],
            distances=CONFIG["distances"],
            errors=thin(errors, 3),
            top=float(np.ceil(errors.max() * 10) / 10),
            rows=[0, 0.1, 0.2, 0.3] if errors.max() < 0.4 else [0, 0.25, 0.5, 0.75],
            maps={k: packed(m, 10.0) for k, m in small.items()},
            full=400,
            far=[round(k * CELL) for k in range(size)],
            along=thin({k: v[:size] for k, v in along.items()}, 3),
            axisTop=600,
            axisRows=[0, 200, 400, 600],
            near=thin(dict(mast=share("mast"), column=share("column"))),
            torn=f["torn"]["count"],
            ratio=thin(
                float(middle(maps["mean"])[near].mean() / along["full"][near].mean()), 3
            ),
        ),
    )
    print(
        thin(
            {
                k: middle(m)[[5, 10, 20, 50, 100]]
                for k, m in maps.items()
                if len(m) > 100
            },
            3,
        )
    )
    print(thin(errors, 3).__repr__(), share("mast")[5:30:5], share("column")[5:60:10])
