"""The maps of every night, and how large and how cold the wake was.

    pixi run dvc repro reports/gp-hurricane-wake/dvc.yaml:wake

The wake is where the sea is more than a degree colder than on 7 September, the last night before the hurricane came into
the box. Both nights are uncertain, so 200 samples of the field are drawn for both of them together.
"""

import csv
import json

import jax
import jax.numpy as jnp
import numpy as np
from model import (
    HERE,
    HOURS,
    MIDNIGHT,
    NIGHTS,
    SEED,
    Sea,
    celsius,
    flat,
    kernel,
    load,
    patterns,
    predict,
    write_json,
)

from geobench.tutorials.settings import read_settings


CONFIG = read_settings(__file__)


CELL, WIDE, TALL = (
    CONFIG["cell"],
    CONFIG["wide"],
    CONFIG["tall"],
)  # km, and the number of squares of the map
CORNER = CONFIG["corner"]
BEFORE, DRAWS = CONFIG["before"], CONFIG["draws"]  # night 6 is 7 September
FROM_TRACK = CONFIG["from_track"]  # km: what is further away is not the hurricane's


@jax.jit
def sampled(theta, places, state, new, noise):
    """Samples of the field at all of `new` together: what the places know, and what they can't see."""
    guide, U = state.guide(), patterns(theta, places, new)
    known = U @ guide.scale_tril
    cov = kernel(theta)(new, new) - U @ U.T + known @ known.T
    return (U @ guide.mean)[:, None] + jnp.linalg.cholesky(
        cov + 1e-6 * jnp.eye(len(new))
    ) @ noise


if __name__ == "__main__":
    level = json.loads((HERE / "fits/fit.json").read_text())["level"]
    sea, rng = Sea(), np.random.default_rng([SEED, 5])
    column, row = np.floor((sea.pixel - CORNER) / CELL).astype(int).T
    cell = np.where(
        (column >= 0) & (column < WIDE) & (row >= 0) & (row < TALL),
        row * WIDE + column,
        -1,
    )
    looks = sea.sst.reshape(NIGHTS, HOURS, -1)
    warm, count = np.zeros((NIGHTS, WIDE * TALL)), np.zeros((NIGHTS, WIDE * TALL))
    for night in range(NIGHTS):
        for look in looks[night]:
            good = (look > 0) & (cell >= 0)
            warm[night] += np.bincount(cell[good], celsius(look[good]), WIDE * TALL)
            count[night] += np.bincount(cell[good], minlength=WIDE * TALL)
    seen = np.where(count > 50, warm / np.maximum(count, 1), np.nan)
    water = (
        count.sum(0) > 2000
    )  # land and the corners outside the box never have readings
    grid = np.stack(
        np.meshgrid(
            CORNER[0] + CELL * (np.arange(WIDE) + 0.5),
            CORNER[1] + CELL * (np.arange(TALL) + 0.5),
        ),
        -1,
    ).reshape(-1, 2)
    with (HERE / "data/track.csv").open() as file:
        path = flat(
            *np.array(
                [(float(row["LAT"]), float(row["LON"])) for row in csv.DictReader(file)]
            ).T
        )
    near = (
        np.min(np.hypot(*(grid[:, None] - path[None]).transpose(2, 0, 1)), 1)
        < FROM_TRACK
    )
    wet = grid[water]
    at_night = lambda n, where=wet: jnp.asarray(
        np.concatenate([where, np.full((len(where), 1), n + MIDNIGHT)], 1)
    )
    close = grid[water & near]

    # how much of the sea each night shows, in the seven looks together
    nights = [
        dict(
            count=int((looks[n] > 0).sum()), share=float((count[n, water] > 50).mean())
        )
        for n in range(NIGHTS)
    ]
    said, maps = (
        dict(cells=int(water.sum()), near=int((water & near).sum()), nights=nights),
        dict(seen=seen.astype("f4"), water=water, near=near, grid=grid),
    )
    for name in ("grouped", "alone"):
        theta, places, state = load(name)
        means, bars = np.full((2, NIGHTS, len(grid)), np.nan)
        noise = jnp.asarray(rng.standard_normal((2 * len(close), DRAWS)))
        for n in range(NIGHTS):
            mean, var = predict(theta, places, state, at_night(n))
            means[n, water], bars[n, water] = np.asarray(mean) + level, np.sqrt(var)
        rows = []
        for n in range(NIGHTS):
            if n == BEFORE:
                area = np.zeros(DRAWS)
            else:
                both = np.asarray(
                    sampled(
                        theta,
                        places,
                        state,
                        jnp.concatenate([at_night(BEFORE, close), at_night(n, close)]),
                        noise,
                    )
                )
                area = (both[: len(close)] - both[len(close) :] > 1.0).sum(0) * CELL**2
            best = means[BEFORE, water] - means[n, water]
            rows.append(
                dict(
                    night=n,
                    area=float(((best > 1) & near[water]).sum() * CELL**2),
                    low=np.percentile(area, 2.5),
                    middle=np.median(area),
                    high=np.percentile(area, 97.5),
                    coldest=float(best[near[water]].max()),
                    mean=float(best[near[water]].mean()),
                    bar=float(bars[n, water].mean()),
                )
            )
        said[name] = rows
        # where the sea lost the most, and how far that is from the track (positive: to the right of it)
        loss = np.where(water & near, means[BEFORE] - means, -np.inf)
        night, at = np.unravel_index(loss.argmax(), loss.shape)
        k = int(np.hypot(*(path - grid[at]).T).argmin())
        away, along = grid[at] - path[k], path[k + 1] - path[k - 1]
        said[f"{name}_coldest"] = dict(
            night=int(night),
            place=grid[at].tolist(),
            before=means[BEFORE, at],
            after=means[night, at],
            from_track=float(
                np.hypot(*away) * np.sign(away[0] * along[1] - away[1] * along[0])
            ),
        )
        print(said[f"{name}_coldest"])
        maps |= {f"{name}_mean": means.astype("f4"), f"{name}_bar": bars.astype("f4")}
        print(
            name,
            *[{k: round(v, 2) for k, v in r.items()} for r in rows[BEFORE:]],
            sep="\n",
            flush=True,
        )
    np.savez_compressed(HERE / "fits/maps.npz", **maps)
    write_json("wake", said)
