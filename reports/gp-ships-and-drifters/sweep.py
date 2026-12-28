"""The drifters' record with more and more noise added, in all three ways. Writes `fits/sweep.json`."""

import json

import numpy as np
from model import HERE, readings, sample

from geobench.tutorials.settings import read_settings


CONFIG = read_settings(__file__)


ADDED = CONFIG["added"]  # °C

if __name__ == "__main__":
    d, rng, rows = readings()["drifters"], np.random.default_rng(CONFIG["seed"]), []
    normal = rng.standard_normal(len(d))
    for added in ADDED:
        noisy = np.column_stack([d[:, 0], d[:, 1] + added * normal])
        for way in ("marginal", "centred", "noncentred"):
            _, cost = sample(way, noisy, warmup=300, draws=300, depth=9)
            rows.append(dict(added=added, way=way, **cost))
    (HERE / "fits").mkdir(exist_ok=True)
    (HERE / "fits/sweep.json").write_text(json.dumps(rows, indent=1))
