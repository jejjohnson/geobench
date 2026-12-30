"""Every pixel of the box: its settings, its curve without gaps, and how often it was harvested."""

import json
import time

import jax
import numpy as np
from model import CONFIG as MODEL
from model import GRID, HERE, SIZES, evidence_table, group, looks, pack, predict

from geobench.tutorials.settings import read_settings


CONFIG = read_settings(__file__)


@jax.jit
def average(weight, grid, day, y, there, at):
    """Mean and spread of one pixel's curve, over its settings."""
    mean, var = jax.vmap(predict, (0, None, None, None, None))(grid, day, y, there, at)
    middle = weight @ mean
    return middle, jax.numpy.sqrt(weight @ (var + (mean - middle) ** 2))


if __name__ == "__main__":
    day, index = looks()
    seen, size = pack(day, index), MODEL["batch"]
    start = time.perf_counter()
    table = evidence_table(seen, size)
    seconds = dict(table=time.perf_counter() - start)
    share, weight = group(table)
    top = np.argsort(-weight, 1)[:, : CONFIG["top"]]
    kept = np.take_along_axis(weight, top, 1)
    left_out = 1 - kept.sum(1)
    kept /= kept.sum(1, keepdims=True)
    at = np.arange(CONFIG["days"][0], CONFIG["days"][1] + 1, CONFIG["days"][2], float)
    start = time.perf_counter()
    batch = jax.jit(jax.vmap(average, (0, 0, 0, 0, 0, None)))
    parts = [
        batch(
            kept[i : i + size],
            GRID[top[i : i + size]],
            *(a[i : i + size] for a in seen),
            at,
        )
        for i in range(0, len(table), size)
    ]
    mean, sd = (np.concatenate([np.asarray(p[k]) for p in parts]) for k in (0, 1))
    seconds["predict"] = time.perf_counter() - start
    # a harvest: the curve falls by `drop` within `within` days, and falls that follow each other are one
    step = CONFIG["within"] // CONFIG["days"][2]
    falls = mean[:, :-step] - mean[:, step:] > CONFIG["drop"]
    harvests = (falls[:, 1:] & ~falls[:, :-1]).sum(1) + falls[:, 0]
    settings = weight @ GRID
    best = GRID[table.sum(0).argmax()]
    clear = np.isfinite(index)
    said = dict(
        shared=np.exp(best).tolist(), pixels=len(table), looks=[int(v) for v in np.percentile(clear.sum(1), [0, 50, 100])], patterns=len(np.unique(clear, axis=0)), seconds=seconds,
        share=share.reshape(len(SIZES), -1).tolist(), gain=float((table.max(1) - table[:, table.sum(0).argmax()]).mean()),
        memory=np.exp(np.percentile(settings[:, 1], [5, 25, 50, 75, 95])).tolist(), size=np.exp(np.percentile(settings[:, 0], [5, 50, 95])).tolist(),
        harvests=np.bincount(harvests).tolist(), memory_by_harvests=[float(np.exp(np.median(settings[harvests == k, 1]))) for k in range(harvests.max() + 1) if (harvests == k).any()],
        spread=float(sd.mean()), left_out=float(left_out.mean()),
    )  # fmt: skip
    (HERE / "fits").mkdir(exist_ok=True)
    np.savez_compressed(
        HERE / "fits/fields.npz",
        at=at,
        mean=mean.astype(np.float32),
        sd=sd.astype(np.float32),
        settings=settings.astype(np.float32),
        harvests=harvests,
    )
    (HERE / "fits/fields.json").write_text(json.dumps(said))
    print({k: v for k, v in said.items() if k != "share"})
