"""Tutorial 18.1: the model with sizes once more, after the largest quake of the year has got the magnitude that other catalogues give it. Writes `fits/corrected.json`.

pixi run dvc repro reports/xev-checked-events/dvc.yaml:fit_corrected
"""

import json
from pathlib import Path

import jax.numpy as jnp
import numpy as np
import pandas as pd
from fit_rescaling import chances, look, score
from quakes import CONFIG as RECORD
from quakes import DAYS, SEEN, START
from rescaling import again, checks, fitted, log_likelihood, quakes_with_sizes, rescaled

from geobench.tutorials.runs import run_jobs
from geobench.tutorials.settings import read_settings


CONFIG = read_settings(__file__)
HERE = Path(__file__).parent


def corrected():
    """The quakes, with the other magnitude for one of them, and the magnitude that it has in the catalogue."""
    times, sizes = quakes_with_sizes()
    when = (pd.Timestamp(CONFIG["when"]) - START) / pd.Timedelta("1D")
    which = np.abs(times - when).argmin()
    if abs(times[which] - when) > CONFIG["within"] / 86400:
        raise ValueError("there's no quake at that time")
    before = sizes[which] + RECORD["magnitude"]
    sizes[which] = CONFIG["magnitude"] - RECORD["magnitude"]
    return times, sizes, float(before)


if __name__ == "__main__":
    times, sizes, before = corrected()
    seen, all_of = times < SEEN, np.ones(len(times), bool)
    p, early = (
        fitted("sizes", times, sizes, DAYS),
        fitted("sizes", times[seen], sizes[seen], SEEN),
    )
    tasks = [("sizes", tuple(p), DAYS, s, sizes) for s in range(CONFIG["copies"])]
    runs = run_jobs(again, tasks, **CONFIG["jobs"])
    ticks, last = rescaled("sizes", p, times, sizes, 0.0, DAYS)
    later, later_last = rescaled("sizes", early, times, sizes, SEEN, DAYS)
    found = checks(ticks, last, sizes)
    base = score(
        "constant", fitted("constant", times[seen], sizes[seen], SEEN), times, sizes
    )
    likely = lambda q, s: float(
        log_likelihood("sizes", jnp.asarray(q), times, jnp.asarray(s), all_of, DAYS)
    )
    _, as_given = quakes_with_sizes()
    out = dict(
        before=before,
        numbers=p.tolist(),
        checks=found,
        against=chances(found, len(ticks), runs, "fitted"),
        records=sum("fitted" in r for r in runs),
        better=likely(p, sizes)
        - likely(fitted("sizes", times, as_given, DAYS), as_given),
        **look(ticks, last),
        hidden=dict(
            checks=checks(later, later_last, sizes[~seen]),
            gain=(score("sizes", early, times, sizes) - base) / len(later),
            expected=later_last,
        ),
    )
    (HERE / "fits/corrected.json").write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))
