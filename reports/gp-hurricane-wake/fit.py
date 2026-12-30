"""Settings, places and summary from random batches, for several numbers of places and two ways to count the readings.

pixi run dvc repro reports/gp-hurricane-wake/dvc.yaml:fit
"""

import time

import jax.numpy as jnp
import numpy as np
from model import (
    BATCH,
    PLACES,
    SEED,
    STEPS,
    Sea,
    first_places,
    guess,
    predict,
    save,
    train,
    write_json,
)

from geobench.tutorials.settings import read_settings


CONFIG = read_settings(__file__)


RUNS = {
    name: (PLACES if places is None else places, grouped)
    for name, (places, grouped) in CONFIG["runs"].items()
}

if __name__ == "__main__":
    sea = Sea()
    # readings to watch the training with: one of each of 5,000 random groups
    check, truth = sea.batch(np.random.default_rng([SEED, 1]), 5000, True)
    level = float(truth.mean())
    check = jnp.asarray(check)
    said = dict(
        level=level,
        readings=len(sea),
        groups=sea.groups,
        batch=BATCH,
        steps=STEPS,
        runs={},
    )
    for name, (count, grouped) in RUNS.items():
        rng = np.random.default_rng([SEED, 2])
        # all runs start from places that are drawn in the same way, by group
        places, trace = first_places(sea, count, rng, guess()), []
        start = time.perf_counter()

        def look(step, theta, places, state, trace=trace, start=start):
            mean, var = predict(theta, places, state, check)
            miss = np.asarray(mean) + level - truth
            trace.append(
                dict(
                    step=step,
                    seconds=time.perf_counter() - start,
                    settings=np.exp(theta).tolist(),
                    miss=np.sqrt((miss**2).mean()),
                    bar=np.sqrt(np.asarray(var)).mean(),
                )
            )

        theta, places, state, values = train(
            sea, level, guess(), places, rng, grouped=grouped, look=look
        )
        save(name, theta, places, state)
        said["runs"][name] = dict(
            places=count,
            grouped=grouped,
            settings=np.exp(theta).tolist(),
            seconds=time.perf_counter() - start,
            bound=float(np.mean(values[-100:])),
            values=values,
            trace=trace,
        )
        print(
            name,
            np.exp(theta).round(3),
            trace[-1],
            said["runs"][name]["bound"],
            flush=True,
        )
    write_json("fit", said)
