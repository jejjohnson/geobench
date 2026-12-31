"""Tutorial 22.6: a GP over space and time on top of the rate of 22.5, with the numbers that the known years make most likely. Writes `fits/field_numbers.json`.

pixi run dvc repro reports/xev-fires-by-day/dvc.yaml:fit_field
"""

import json

import jax.numpy as jnp
import numpy as np
from by_day import HERE, Days
from field import Field

from geobench.tutorials.runs import run_jobs
from geobench.tutorials.settings import read_settings


CONFIG = read_settings(__file__)


def start(parts):
    days = Days()
    base = np.load(HERE / "fits/dryness.npz")["two"].astype(float)
    return days, base, Field(np.stack([days.east, days.north], 1), parts)


def learn(name):
    """Fit the numbers of a field with some parts on the known days."""
    days, base, field = start(CONFIG["sets"][name])
    q = field.fit(days.counts[:, days.known], base[:, days.known])
    evidence = field.filter(jnp.asarray(q), jnp.asarray(days.counts), jnp.asarray(base), False)[0]
    return dict(q=q, evidence=np.asarray(evidence))


if __name__ == "__main__":
    fits = dict(zip(CONFIG["sets"], run_jobs(learn, [(k,) for k in CONFIG["sets"]], cores=CONFIG["cores"]), strict=True))
    known, out = Days().known, {}
    for name, found in fits.items():
        s, length, tau, own, level = (np.asarray(v).tolist() for v in start(CONFIG["sets"][name])[2].split(jnp.asarray(found["q"])))
        out[name] = dict(size=s, km=length, days=tau, own=own, level=level, evidence=float(found["evidence"][known].sum()), hidden=float(found["evidence"][~known].sum()))
        print(name, out[name])
    (HERE / "fits/field_numbers.json").write_text(json.dumps(out, indent=1))
