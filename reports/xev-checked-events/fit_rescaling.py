"""Tutorial 18.1: the clocks of four rates of the quakes of Central Italy, what four checks say about them, and which check finds which mistake on made records. Writes `fits/rescaling.json`.

pixi run dvc repro reports/xev-checked-events/dvc.yaml:fit_rescaling
"""

import json
from pathlib import Path

import jax.numpy as jnp
import numpy as np
from quakes import DAYS, SEEN
from rescaling import (
    CHECKS,
    CONFIG as RULES,
    MODELS,
    again,
    checks,
    fitted,
    log_likelihood,
    mistake,
    quakes_with_sizes,
    rescaled,
)
from scipy import stats

from geobench.tutorials.runs import run_jobs
from geobench.tutorials.settings import read_settings


CONFIG = read_settings(__file__)
HERE = Path(__file__).parent


def worth(values, events):
    """The checks times √n, which is about the same for a short record and a long one."""
    return np.abs(values) * np.sqrt(events)


def chances(found, events, runs, with_numbers):
    """How often a record without a mistake looks at least as bad, for each check."""
    out = {}
    for check in CHECKS:
        usual = np.array(
            [
                worth(r[with_numbers][check], r["events"])
                for r in runs
                if with_numbers in r
            ]
        )
        ours = worth(found[check], events)
        out[check] = dict(
            chance=float((1 + (usual >= ours).sum()) / (1 + len(usual))),
            limit=float(np.quantile(usual, 1 - CONFIG["alarm"]) / np.sqrt(events)),
        )
    return out


def look(ticks, last):
    """What else the clock shows: how many short and long gaps there are, and how far the count runs ahead of it."""
    gaps = np.diff(ticks, prepend=0.0)
    ahead = np.arange(1, len(ticks) + 1) - ticks
    short, long = CONFIG["short"], CONFIG["long"]
    return dict(
        expected=last,
        came=len(ticks),
        longest=float(gaps.max()),
        short=[float((gaps < short).mean()), float(-np.expm1(-short))],
        long=[float((gaps > long).mean()), float(np.exp(-long))],
        ahead=float(ahead.max()),
        ahead_at=int(ahead.argmax()),
        behind=float(ahead.min()),
        # the median of the gaps in the largest quarter that follow gaps in the smallest quarter, and the other way round
        after=[
            float(np.median(gaps[1:][gaps[:-1] < np.quantile(gaps, 0.25)])),
            float(np.median(gaps[1:][gaps[:-1] > np.quantile(gaps, 0.75)])),
        ],
    )


def score(kernel, p, times, sizes):
    """The log-probability of the hidden quakes."""
    p, whole = jnp.asarray(p), jnp.ones(len(times), bool)
    seen = times < SEEN
    if kernel == "constant":
        return float((~seen).sum() * np.log(p[0]) - p[0] * (DAYS - SEEN))
    one = log_likelihood(kernel, p, jnp.asarray(times), jnp.asarray(sizes), whole, DAYS)
    two = log_likelihood(
        kernel, p, jnp.asarray(times[seen]), jnp.asarray(sizes[seen]), whole[seen], SEEN
    )
    return float(one - two)


def study(rows):
    """For each mistake and length of the record: how often each check finds it, when it gives a false alarm in 5 % of the records without a mistake. And how often the limit of the textbooks finds it, which holds for numbers that weren't fitted."""
    out = {}
    for name in RULES["mistakes"]:
        out[name] = {}
        for events in RULES["lengths"]:
            runs = [r for r in rows if r["name"] == name and r["events"] == events]
            runs = [r for r in runs if "right" in r]
            cell = dict(records=len(runs))
            for check in CHECKS:
                wrong = np.array([worth(r["wrong"][check], r["came"]) for r in runs])
                right = [worth(r["right"][check], r["right_came"]) for r in runs]
                limit = np.quantile(right, 1 - CONFIG["alarm"])
                cell[check] = float((wrong > limit).mean())
            book = stats.kstwobign.isf(CONFIG["alarm"])
            for kind, came in (("wrong", "came"), ("right", "right_came")):
                values = np.array([worth(r[kind]["gaps"], r[came]) for r in runs])
                cell[f"book_{kind}"] = float((values > book).mean())
            out[name][str(events)] = cell
            print(name, events, {k: round(v, 3) for k, v in cell.items()})
    return out


if __name__ == "__main__":
    times, sizes = quakes_with_sizes()
    seen, seeds = times < SEEN, range(CONFIG["copies"])
    whole = {k: fitted(k, times, sizes, DAYS) for k in MODELS}
    early = {k: fitted(k, times[seen], sizes[seen], SEEN) for k in MODELS}
    tasks = [(k, tuple(whole[k]), DAYS, s, sizes) for k in MODELS for s in seeds]
    runs = run_jobs(again, tasks, **CONFIG["jobs"])
    base = score("constant", early["constant"], times, sizes)
    out = dict(quakes=len(times), hidden=int((~seen).sum()), models={})
    for i, k in enumerate(MODELS):
        mine = runs[i * len(seeds) : (i + 1) * len(seeds)]
        ticks, last = rescaled(k, whole[k], times, sizes, 0.0, DAYS)
        later, later_last = rescaled(k, early[k], times, sizes, SEEN, DAYS)
        found = checks(ticks, last, sizes)
        later_found = checks(later, later_last, sizes[~seen])
        out["models"][k] = dict(
            whole=dict(
                numbers=whole[k].tolist(),
                checks=found,
                against=chances(found, len(ticks), mine, "fitted"),
                against_known=chances(found, len(ticks), mine, "known"),
                # the chance by the textbook, as if nothing had been fitted
                book=float(stats.kstwo.sf(found["gaps"], len(ticks))),
                records=sum("fitted" in r for r in mine),
                ran_away=sum(r["events"] > RULES["most"] for r in mine),
                **look(ticks, last),
            ),
            hidden=dict(
                numbers=early[k].tolist(),
                checks=later_found,
                gain=(score(k, early[k], times, sizes) - base) / len(later),
                **look(later, later_last),
            ),
        )
        print(k, json.dumps(out["models"][k]))
    tasks = [
        (name, events, s)
        for events in reversed(RULES["lengths"])
        for name in RULES["mistakes"]
        for s in range(CONFIG["records"])
    ]
    out["study"] = study(run_jobs(mistake, tasks, **CONFIG["jobs"]))
    (HERE / "fits/rescaling.json").write_text(json.dumps(out, indent=1))
