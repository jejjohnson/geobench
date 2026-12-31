"""How sure are we of the branching ratio? Posteriors with three priors, day after day as the record grows, and for four magnitudes. Writes `fits/branching.json`.

pixi run dvc repro reports/xev-central-italy/dvc.yaml:fit_branching
"""

import json

import numpy as np
from posterior import posterior, within
from quakes import DAYS, HERE, make, quakes, triple

from geobench.tutorials.runs import run_jobs
from geobench.tutorials.settings import read_settings


CONFIG = read_settings(__file__)
KINDS = ("exponential", "power")


def summary(kernel, p, worth):
    year = within(kernel, p, CONFIG["span"])
    return dict(
        numbers=[triple(row) for row in p],
        year=triple(year),
        above=float((p[1] > 1).mean()),
        above_year=float((year > 1).mean()),
        family=triple(1 / np.maximum(1 - p[1], 1e-9)) if (p[1] < 1).all() else None,
        worth=worth,
    )


def with_prior(kernel, prior, end):
    """One prior and one record. The draws are kept, for the figures."""
    rng = np.random.default_rng(CONFIG["seed"])
    p, _, worth = posterior(kernel, prior, quakes(), float(end), rng)
    return dict(
        kernel=kernel,
        prior=prior,
        end=end,
        draws=p.tolist(),
        **summary(kernel, p, worth),
    )


def one_day(kernel, end):
    """What the record until this day says, and what comes in the next days: with all the draws, and with the peak of the posterior only."""
    rng, times = np.random.default_rng([CONFIG["seed"], end]), quakes()
    p, best, worth = posterior(kernel, "flat", times, float(end), rng)
    until, past = end + CONFIG["ahead"], times[times < end]
    counts = {}
    for name, numbers in (("draws", p), ("best", best)):
        copy, _ = make(kernel, numbers, float(end), until, p.shape[1], rng, past)
        counts[name] = triple(np.bincount(copy, minlength=p.shape[1]))
    came = int(((times >= end) & (times < until)).sum())
    return dict(
        kernel=kernel, end=end, came=came, next=counts, **summary(kernel, p, worth)
    )


def with_magnitude(kernel, magnitude):
    rng = np.random.default_rng(CONFIG["seed"])
    times = quakes(magnitude)
    p, _, worth = posterior(kernel, "flat", times, DAYS, rng)
    return dict(
        kernel=kernel,
        magnitude=magnitude,
        events=len(times),
        **summary(kernel, p, worth),
    )


def scores(rows):
    """How good the forecasts are: over all days, the first ones and the later ones, with all the draws and with the peak only."""
    ends = np.array([r["end"] for r in rows])
    came = np.array([r["came"] for r in rows])
    parts = dict(
        all=ends > 0, first=ends < CONFIG["later"], later=ends >= CONFIG["later"]
    )
    out = {}
    for how in ("draws", "best"):
        middle, low, high = np.array([r["next"][how] for r in rows]).T
        inside = (came >= low) & (came <= high)
        # one more on both sides because of the zeros, as in 16.2
        off = np.abs(np.log((middle + 1) / (came + 1)))
        out[how] = {
            part: dict(
                days=int(which.sum()),
                inside=float(inside[which].mean()),
                factor=float(np.exp(off[which].mean())),
            )
            for part, which in parts.items()
        }
    return out


def job(name, *task):
    return globals()[name](*task)


if __name__ == "__main__":
    days = range(CONFIG["first"], int(DAYS) - CONFIG["ahead"] + 1)
    tasks = [
        ("with_prior", kernel, prior, end)
        for kernel in KINDS
        for prior in ("flat", "few", "open")
        for end in CONFIG["priors_at"]
    ]
    tasks += [("one_day", kernel, day) for kernel in KINDS for day in days]
    tasks += [("with_magnitude", k, m) for k in KINDS for m in CONFIG["magnitudes"]]
    done = run_jobs(job, tasks, cores=CONFIG["cores"])
    found = {"with_prior": [], "one_day": [], "with_magnitude": []}
    for task, result in zip(tasks, done, strict=True):
        found[task[0]].append(result)
    days = {k: [r for r in found["one_day"] if r["kernel"] == k] for k in KINDS}
    out = dict(
        priors=found["with_prior"],
        days=days,
        scores={k: scores(rows) for k, rows in days.items()},
        magnitudes=found["with_magnitude"],
    )
    (HERE / "fits/branching.json").write_text(json.dumps(out))
    print(json.dumps(out["scores"], indent=1))
