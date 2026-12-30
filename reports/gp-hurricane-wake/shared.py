"""How far the pixels share their error: what a first map leaves over, compared with itself at some distance or later.

    pixi run dvc repro reports/gp-hurricane-wake/dvc.yaml:shared

The first map is an exact GP on 5,000 random readings. In what it leaves over, two pixels that are 9 km or an hour apart
are far from independent. The side of the squares in `model.py` is the distance at which the correlation is 1/e.
"""

import jax
import jax.numpy as jnp
import numpy as np
from model import HOURS, SEED, Sea, celsius, exact_weights, guess, kernel, write_json

from geobench.tutorials.settings import read_settings


CONFIG = read_settings(__file__)


THIN = CONFIG["thin"]  # every fourth pixel in each direction

if __name__ == "__main__":
    sea, rng = Sea(), np.random.default_rng(SEED)
    x, y = sea.batch(rng, 5000, False)
    level = y.mean()
    weights = exact_weights(guess(), jnp.asarray(x), jnp.asarray(y - level))
    guessed = jax.jit(lambda new: kernel(guess())(new, jnp.asarray(x)) @ weights)
    hours, rows, columns = sea.sst.shape
    pick = (
        np.arange(rows)[::THIN, None] * columns + np.arange(columns)[::THIN]
    ).ravel()
    left = np.full((hours, len(pick)), np.nan)
    for h in range(hours):
        seen = sea.sst[h].ravel()[pick]
        good = seen > 0
        new = np.concatenate(
            [sea.pixel[pick[good]], np.full((good.sum(), 1), sea.time[h])], 1
        )
        if len(new):
            # the same shape every time, so that the function is compiled once
            pad = np.resize(new, (len(pick), 3))
            left[h, good] = (
                celsius(seen[good])
                - level
                - np.asarray(guessed(jnp.asarray(pad)))[: len(new)]
            )
    left = left.reshape(hours, *sea.sst[0, ::THIN, ::THIN].shape)
    total = np.nanmean(left**2)

    def alike(a, b):
        both = np.isfinite(a) & np.isfinite(b)
        return float((a[both] * b[both]).mean() / total)

    east = sea.pixel[pick, 0].reshape(left.shape[1:])
    step = float(np.median(np.diff(east, axis=1)))
    far = [
        dict(
            km=k * step,
            correlation=alike(left[:, :, k:], left[:, :, :-k]) if k else 1.0,
        )
        for k in range(25)
    ]
    night = np.arange(hours) // HOURS
    later = [
        dict(
            hours=k,
            correlation=alike(
                left[k:][night[k:] == night[:-k]], left[:-k][night[k:] == night[:-k]]
            )
            if k
            else 1.0,
        )
        for k in range(HOURS)
    ]
    nights = [
        dict(nights=k, correlation=alike(left[k * HOURS :], left[: -k * HOURS]))
        for k in range(1, 11)
    ]
    below = next(i for i, row in enumerate(far) if row["correlation"] < np.exp(-1))
    a, b = far[below - 1], far[below]
    reach = a["km"] + (b["km"] - a["km"]) * (a["correlation"] - np.exp(-1)) / (
        a["correlation"] - b["correlation"]
    )
    write_json(
        "shared",
        dict(
            left_over=np.sqrt(total),
            reach=reach,
            groups=sea.groups,
            readings=len(sea),
            count=np.percentile(sea.count, [5, 50, 95]).tolist(),
            far=far,
            later=later,
            nights=nights,
        ),
    )
