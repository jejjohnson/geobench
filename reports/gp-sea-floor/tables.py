"""Runs on regular tables, and runs all over the box: nothing is searched here. The emulators are judged on them, and two figures show them."""

import numpy as np
from misfit import batch
from ocean import HERE
from scipy.stats import qmc
from search import LEAST, MOST, scaled

from geobench.tutorials.runs import run_jobs
from geobench.tutorials.settings import read_settings


CONFIG = read_settings(__file__)


def runs(sources):
    """What the comparison says of many sources, (sources, 3)."""
    parts = np.array_split(np.asarray(sources, float), CONFIG["jobs"])
    return np.concatenate(
        [one["said"] for one in run_jobs(batch, [(part.tolist(),) for part in parts])]
    )


if __name__ == "__main__":
    fixed = np.array(CONFIG["fixed"])
    line = np.tile(fixed, (CONFIG["line"], 1))
    line[:, 0] = np.linspace(LEAST[0], MOST[0], CONFIG["line"])
    along, across = (
        np.linspace(LEAST[k], MOST[k], n) for k, n in enumerate(CONFIG["plane"])
    )
    plane = np.tile(fixed, (len(across), len(along), 1))
    plane[..., 0], plane[..., 1] = along, across[:, None]
    everywhere = scaled(qmc.Sobol(4, seed=CONFIG["seed"]).random(CONFIG["everywhere"]))
    wide = np.array(CONFIG["top"])
    top = np.clip(
        fixed
        + wide * (2 * qmc.Sobol(4, seed=CONFIG["seed"]).random(CONFIG["near"]) - 1),
        LEAST,
        MOST,
    )
    kinds = dict(line=line, plane=plane.reshape(-1, 4), everywhere=everywhere, top=top)
    said = np.split(
        runs(np.concatenate(list(kinds.values()))),
        np.cumsum([len(v) for v in kinds.values()])[:-1],
    )
    (HERE / "fits").mkdir(exist_ok=True)
    np.savez_compressed(
        HERE / "fits/tables.npz",
        along=along,
        across=across,
        **{f"{k}_source": v for k, v in kinds.items()},
        **{f"{k}_said": v for k, v in zip(kinds, said, strict=True)},
    )
    print({k: v[:, 0].min().round(3) for k, v in zip(kinds, said, strict=True)})
