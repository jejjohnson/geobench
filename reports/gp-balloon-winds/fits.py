"""The settings of every model, from every second map."""

import json
import sys
import time

import jax.numpy as jnp
import numpy as np
from balloons import HERE, maps
from model import HEIGHTS, WINDS, fit


def half(got, start):
    """Every second map: the even ones for the fits, the odd ones for the scores."""
    return {
        k: v[start::2] if k in ("day", "height", "wind") else v for k, v in got.items()
    }


if __name__ == "__main__":
    learn, kept = half(maps(), 0), {}
    for kind in sys.argv[1:] or (*WINDS, *HEIGHTS):
        start = time.time()
        settings, score = fit(kind, learn)
        said = {
            k: np.round(np.asarray(v if k == "mixing" else jnp.exp(v)), 5).tolist()
            for k, v in settings.items()
        }
        kept[kind] = dict(
            settings=said,
            evidence=round(score, 1),
            seconds=round(time.time() - start, 1),
        )
        print(kind, kept[kind], flush=True)
    (HERE / "fits").mkdir(exist_ok=True)
    (HERE / "fits/settings.json").write_text(json.dumps(kept))
