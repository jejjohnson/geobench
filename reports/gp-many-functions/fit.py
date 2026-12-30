"""The maps with and without each tie, and what they say about buoys that were left out.

    pixi run dvc repro reports/gp-many-functions/dvc.yaml:fit

- `fits/sea.json`: the settings of the height, from the heights alone.
- `fits/maps.npz`: height, current and temperature on noon of 10 February for every choice of ties.
- `fits/left_out.csv`: every buoy's days, predicted without its group (and once without only itself).
- `fits/scores.csv`: score and settings of every choice.
"""

import json
from concurrent.futures import ProcessPoolExecutor
from itertools import product

import numpy as np
import pandas as pd
from model import (
    HERE,
    NAMES,
    NOON,
    START,
    Buoys,
    fit_sea,
    given_heights,
    readings,
    rows,
    stack,
)


def everything():
    """The readings of the buoys and the map, after the heights."""
    heights, buoys = readings()
    grid = pd.read_csv(HERE / "data/temperature.csv")
    level = heights["height_cm"].mean(), buoys["temp_c"].mean()
    part = rows(heights["lon"], heights["lat"], heights["day"], "height")
    y = heights["height_cm"].to_numpy() - level[0]
    file = HERE / "fits/sea.json"
    if file.exists():
        sea = np.array(json.loads(file.read_text(encoding="utf-8"))["settings"])
    else:
        sea, score = fit_sea(part, y)
        file.write_text(
            json.dumps(
                dict(
                    settings=sea.tolist(),
                    names=["cm", "km", "days", "noise, cm"],
                    score=score,
                    level_cm=level[0],
                    level_c=level[1],
                )
            ),
            encoding="utf-8",
        )
    at_buoys = [buoys["lon"], buoys["lat"], buoys["day"]]
    on_grid = [grid["lon"], grid["lat"], NOON]
    # a temperature reads the value of the height, times a ratio that comes later
    kinds = [("height", "warmth"), ("east", "east"), ("north", "north")]
    new = stack(
        *(rows(*at_buoys, look) for look, _ in kinds),
        *(rows(*on_grid, look) for look, _ in kinds),
        rows(*on_grid, "height"),
    )
    kind = np.concatenate(
        [
            np.repeat([name for _, name in kinds], len(buoys)),
            np.repeat([name for _, name in kinds], len(grid)),
            np.repeat("height", len(grid)),
        ]
    )
    count = 3 * len(buoys)
    mean, cov, var = given_heights(part, y, new, sea, np.arange(count))
    readings_ = np.concatenate(
        [buoys["temp_c"] - level[1], buoys["east_ms"], buoys["north_ms"]]
    )
    return (
        Buoys(mean, cov, var, kind, new["at"], new["day"], readings_),
        buoys,
        grid,
        level,
    )


def one_choice(model, ties, n, m, group, who):
    """The maps with these ties, their score, and what they say of the buoys when those are left out."""
    everyone = np.ones(3 * n, bool)
    start = START.copy()
    if not ties[1]:  # then the buoy's own part has to carry the whole current
        start[NAMES.index("stray")] = np.log(0.4)
    p, score = model.fit(ties, everyone, start)
    name = "".join(map(str, ties))
    maps, left = {}, []
    mean, var, _ = model.predict(p, ties, everyone)
    for k, what in enumerate(("warmth", "east", "north", "height")):
        at = slice(3 * n + k * m, 3 * n + (k + 1) * m)
        maps[f"{what}_{name}"], maps[f"{what}_sd_{name}"] = (
            mean[at],
            np.sqrt(np.maximum(var[at], 0)),
        )
    for by, labels in (("group", group), ("buoy", who)):
        for one in np.unique(labels):
            rest = labels != one
            mean, var, noise = model.predict(
                model.fit(ties, rest, p)[0], ties, rest, np.arange(3 * n)
            )
            out = ~rest
            left.append(
                pd.DataFrame(
                    dict(
                        ties=name,
                        hidden=by,
                        buoy=who[out],
                        group=group[out],
                        kind=model.kind[: 3 * n][out],
                        truth=model.y[out],
                        guess=mean[out],
                        sd=np.sqrt(var + noise**2)[out],
                    )
                )
            )
    return (
        maps,
        dict(ties=name, score=score, **dict(zip(NAMES, np.exp(p), strict=True))),
        left,
    )


if __name__ == "__main__":
    (HERE / "fits").mkdir(exist_ok=True)
    model, buoys, grid, level = everything()
    n, m = len(buoys), len(grid)
    group, who = np.tile(buoys["group"], 3), np.tile(buoys["buoy"], 3)
    with ProcessPoolExecutor(4) as pool:
        found = list(
            pool.map(
                one_choice,
                *zip(
                    *[
                        (model, ties, n, m, group, who)
                        for ties in product((0, 1), (0, 1))
                    ],
                    strict=True,
                ),
            )
        )
    maps = {key: value for choice in found for key, value in choice[0].items()}
    scores = [choice[1] for choice in found]
    left = [table for choice in found for table in choice[2]]
    everyone = np.ones(3 * n, bool)
    # one hidden map for both: the temperature has no map of its own
    start = START.copy()
    start[NAMES.index("own")] = np.log(1e-3)
    p, score = model.fit((1, 1), everyone, start, fixed=("own", "own_wide", "own_days"))
    scores.append(
        dict(ties="one map", score=score, **dict(zip(NAMES, np.exp(p), strict=True)))
    )
    # the current is the slope and nothing else
    start = START.copy()
    start[NAMES.index("stray")] = np.log(1e-4)
    p, score = model.fit(
        (0, 1), everyone, start, fixed=("stray", "stray_wide", "stray_days")
    )
    scores.append(
        dict(ties="only slope", score=score, **dict(zip(NAMES, np.exp(p), strict=True)))
    )
    np.savez_compressed(
        HERE / "fits/maps.npz",
        **{key: value.astype(np.float32) for key, value in maps.items()},
    )
    pd.DataFrame(scores).to_csv(
        HERE / "fits/scores.csv", index=False, float_format="%.5g"
    )
    pd.concat(left).to_csv(HERE / "fits/left_out.csv", index=False, float_format="%.5f")
