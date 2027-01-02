"""Tutorials 28.1 and 28.5: each flight hidden in turn, and how many plumes the others say it
should bring. Once with one pace for all flights, once with a pace for each."""

import jax
import numpy as np
from fit_thinned import uneven
from machine import RANGE, REFERENCE, between, eyes, flights, laws, save, share

from geobench.tutorials.settings import read_settings


CONFIG = read_settings(__file__)


if __name__ == "__main__":
    jax.config.update("jax_enable_x64", True)
    rng = np.random.default_rng(CONFIG["seed"])
    record = flights()
    names = np.unique(record.flight)
    keys = jax.random.split(jax.random.key(CONFIG["seed"]), len(names))
    out = []
    for key, name in zip(keys, names, strict=True):
        here = record.flight == name
        mine, rest = record.only(here), record.only(~here)
        some = {k: v[: CONFIG["eyes"]] for k, v in eyes(without=name).items()}
        law = laws(some, rest, key)
        shape = uneven(law, some, rest)["shape"]
        seen = share(
            {k: v[:, None] for k, v in some.items()},
            law["mu"][:, None],
            np.exp(law["spread"])[:, None],
            mine.wind,
        )
        mean = law["pace"] * (np.asarray(seen) @ mine.hours)
        mean = np.repeat(mean, CONFIG["copies"])
        own = rng.gamma(shape, 1 / shape, len(mean))
        n = len(mine.logs)
        found = dict(one_pace=rng.poisson(mean), own_pace=rng.poisson(mean * own))
        out.append(
            dict(
                wind=np.exp(np.median(mine.wind)) * REFERENCE,
                hours=mine.hours.sum(),
                came=n,
                shape=shape,
                **{k: between(v) for k, v in found.items()},
            )
        )
    held = {
        k: sum(f[k][0] <= f["came"] <= f[k][2] for f in out)
        for k in ("one_pace", "own_pace")
    }
    save("flights", dict(flights=out, held=held, level=RANGE[2] - RANGE[0]))
