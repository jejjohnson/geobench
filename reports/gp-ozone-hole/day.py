"""The whole day: the map from all readings, how large the hole is, and what the errors are worth.

    pixi run dvc repro reports/gp-ozone-hole/dvc.yaml:day

Two ways to treat the errors: each pixel has its own, or the pixels of one orbit in the same square share one (then
the variance of each is multiplied by their number). The side of the square is from `shared.py`. The area is counted
on squares of 50 km, in samples of the posterior.
"""

import json

import numpy as np
from model import (
    HERE,
    HOLE,
    SEED,
    Kiss,
    Nystrom,
    Settings,
    add_orbits,
    centres,
    crowd,
    map_places,
    read_day,
    solve,
    total,
)

from geobench.tutorials.settings import read_settings


CONFIG = read_settings(__file__)


FINE, DRAWS, CHUNK = CONFIG["fine"], CONFIG["draws"], CONFIG["chunk"]


def priors(s):
    return {
        "nystrom_400": Nystrom(400, s),
        "kiss_200": Kiss(200.0, s),
        "kiss_100": Kiss(100.0, s),
    }


def areas(after, level, squares, rng):
    """The area below 220 DU in million km²: of the best guess, and of each sample."""
    best = after.predict(squares)[0]
    seeds = rng.integers(2**32)
    # the same weights for every chunk of the map
    below = sum(
        (
            after.draw(squares[i : i + CHUNK], DRAWS, np.random.default_rng(seeds))
            + level
            < HOLE
        ).sum(0)
        for i in range(0, len(squares), CHUNK)
    )
    return float((best + level < HOLE).sum() * FINE**2 / 1e6), below * FINE**2 / 1e6


if __name__ == "__main__":
    fitted = json.loads((HERE / "fits/settings.json").read_text())
    cell = json.loads((HERE / "fits/shared.json").read_text())["cell"]
    s = Settings(**fitted["settings"])
    day = read_day()
    level = day.ozone.mean()
    y = day.ozone - level
    squares, rng = map_places(FINE), np.random.default_rng(SEED)
    grid, inside = centres()
    alone, group = np.ones(len(y)), crowd(day.where, day.orbit, cell)
    said, maps, samples = (
        dict(cell=cell, groups=float((1 / group).sum()), rows=[]),
        {},
        {},
    )

    def run(name, patterns, errors, s):
        after = solve(
            patterns, total(add_orbits(patterns, day, y, 1 / (s.noise**2 * errors)))
        )
        best, drawn = areas(after, level, squares, rng)
        return (
            after,
            dict(
                prior=name,
                places=len(patterns.places),
                score=after.score,
                area=best,
                mean=drawn.mean(),
                bar=drawn.std(ddof=1),
                low=np.percentile(drawn, 2.5),
                high=np.percentile(drawn, 97.5),
            ),
            drawn,
        )

    for name, patterns in priors(s).items():
        for kind, errors in (("alone", alone), ("shared", group)):
            after, row, drawn = run(name, patterns, errors, s)
            mean, var, lost = after.predict(grid[inside])
            field = np.full((3, len(grid)), np.nan)
            field[:, inside] = mean + level, np.sqrt(var), np.sqrt(np.maximum(lost, 0))
            maps[f"{name}_{kind}"], samples[f"{name}_{kind}"] = (
                field.astype("f4"),
                drawn,
            )
            said["rows"].append(
                row
                | dict(
                    errors=kind,
                    sd=np.sqrt(var).mean(),
                    lost=np.sqrt(np.maximum(lost, 0)).mean(),
                )
            )
            print(said["rows"][-1], flush=True)
    # other squares, and the settings of each of the eight draws
    said["by_cell"] = {
        str(other): run(
            "kiss_200", patterns_200, crowd(day.where, day.orbit, other), s
        )[1]
        for patterns_200 in [Kiss(200.0, s)]
        for other in (100.0, 250.0, 1000.0)
    }
    said["by_settings"] = []
    for draw in fitted["draws"]:
        other = Settings(*(draw[name] for name in Settings._fields))
        said["by_settings"].append(
            run("kiss_200", Kiss(200.0, other), group, other)[1]["area"]
        )
    (HERE / "fits/day.json").write_text(
        json.dumps(said, indent=1, default=float) + "\n"
    )
    np.savez_compressed(
        HERE / "fits/day.npz",
        **maps,
        **{f"areas_{name}": drawn for name, drawn in samples.items()},
    )
    print(
        json.dumps(
            {k: v for k, v in said.items() if k != "rows"}, indent=1, default=float
        )
    )
