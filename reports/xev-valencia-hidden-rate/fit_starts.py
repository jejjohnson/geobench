"""Years that share one differential equation and differ in their start: on the wet days of València, and on made years whose wet season comes early or late. Writes `fits/starts.json`.

pixi run dvc repro reports/xev-valencia-hidden-rate/dvc.yaml:fit_starts
"""

import json

import hidden
import jax
import jax.numpy as jnp
import numpy as np
from hidden import FITS, RAIN
from starts import (
    DAYS,
    bound,
    by_year,
    for_all_starts,
    log_likes,
    made,
    made_rate,
    rule,
    seasons,
    taught,
    trained,
)

from geobench.tutorials.grids import weighted_quantiles
from geobench.tutorials.runs import run_jobs
from geobench.tutorials.settings import read_settings


CONFIG = read_settings(__file__)
SEEN, HIDDEN = CONFIG["years"]


def years_of(record):
    """The counts of each day of each year, whether they were measured, which years are hidden, and the true rate if the years are made."""
    if record == "valencia":
        rain, wet, there, late = hidden.record()
        tables = (by_year(v, rain.index) for v in (wet, there, late))
        counts, there, late = tables
        return counts, there, late[:, 0], None
    rng = np.random.default_rng([CONFIG["seed"], record])
    counts, rate = made(rng, SEEN + HIDDEN, record)
    return counts, np.ones(counts.shape, bool), np.arange(len(counts)) >= SEEN, rate


def summed(log_rate, log_weights, counts, there, wet):
    """The log-probability of each year up to the end of August, and of all of it."""
    ends = []
    for one, known in zip(counts, there, strict=True):
        each = log_likes(log_rate, one[None], jnp.asarray(known)[None], wet)[:, 0]
        ends.append(
            [
                float(jax.nn.logsumexp(v.sum(1) + log_weights))
                for v in (each[:, : CONFIG["known"]], each)
            ]
        )
    return np.array(ends)


def one(record, kind, attempt):
    """A fit on the seen years, what the fine rule says about them, and about each hidden one: all of it, and its end given the days before."""
    counts, there, late, _ = years_of(record)
    wet, waves = record == "valencia", seasons()
    key = jax.random.key(attempt)
    year, _ = trained(key, kind, waves, counts[~late], there[~late], wet)
    _, rate, log_weights = for_all_starts(year, waves, *CONFIG["grid"])
    ends = summed(rate, log_weights, counts, there, wet)
    return dict(
        seen=float(ends[~late, 1].sum()),
        whole=float(ends[late, 1].sum()),
        rest=float((ends[late, 1] - ends[late, 0]).sum()),
    )


def reachable(record):
    """The log-probability of the hidden made years for someone who knows how they are made, but not how late or wet each one is."""
    counts, there, late, _ = years_of(record)
    starts, log_weights = rule(*CONFIG["grid"])
    log_rate = np.log(made_rate(record, *starts.T))
    return float(
        summed(log_rate, log_weights, counts[late], there[late], False)[:, 1].sum()
    )


def constant(record):
    """The log-probability of the hidden years under one rate, and under the true one if they are made."""
    counts, there, late, rate = years_of(record)
    wet, known = record == "valencia", there[late]
    flat = (counts * there)[~late].sum() / there[~late].sum()
    if wet:
        flat = -np.log1p(-flat)  # the rate that has this chance of a wet day
    rates = [np.full(known.shape, flat)] + ([] if wet else [rate[late]])
    return [
        sum(
            float(log_likes(np.log(r)[None], c[None], k[None], wet).sum())
            for r, c, k in zip(one, counts[late], known, strict=True)
        )
        for one in rates
    ]


if __name__ == "__main__":
    tasks = [("valencia", "season", 0), ("valencia", "level", 0)]
    tasks += [("valencia", "ode", k) for k in range(CONFIG["tries"])]
    for events in CONFIG["events"]:
        tasks += [(events, "season", 0), (events, "level", 0)]
        tasks += [(events, "ode", k) for k in range(CONFIG["made_tries"])]
    found = dict(zip(tasks, run_jobs(one, tasks, cores=CONFIG["cores"]), strict=True))
    scores = {}
    for record in ("valencia", *CONFIG["events"]):
        still, *best = constant(record)
        rows = {}
        for kind in ("season", "level", "ode"):
            fits = [v for (r, k, _), v in found.items() if (r, k) == (record, kind)]
            top = max(fits, key=lambda one: one["seen"])  # chosen on the seen years
            rows[kind] = dict(
                gain=top["whole"] - still,
                rest=top["rest"],
                tries=[one["whole"] - still for one in fits],
            )
        rows |= {"truth": v - still for v in best}
        if best:
            rows["reachable"] = reachable(record) - still
        scores[str(record)] = rows
        print(record, scores[str(record)], flush=True)

    # the made years of the figure: the paths of the equation, and forecasts from the days so far
    events, waves = CONFIG["figure_events"], seasons()
    counts, there, late, rate = years_of(events)
    tries = [found[events, "ode", k]["seen"] for k in range(CONFIG["made_tries"])]
    key = jax.random.key(int(np.argmax(tries)))
    year, _ = trained(key, "ode", waves, counts[~late], there[~late], False)
    side = np.linspace(*CONFIG["side"], CONFIG["fan"])
    fan = np.stack(np.meshgrid(side, side, indexing="ij"), -1).reshape(-1, 2)
    fan = np.exp(np.asarray(year.log_rate(jnp.asarray(fan), waves)))
    starts, log_rate, log_weights = for_all_starts(year, waves, *CONFIG["grid"])
    paths = np.exp(log_rate)
    shown = np.flatnonzero(late)[: CONFIG["shown"]]
    each = np.asarray(log_likes(log_rate, counts[shown], there[shown], False))
    forecasts = []
    for n in range(len(shown)):
        rows = []
        for days in CONFIG["read"]:
            weight = each[:, n, :days].sum(1) + log_weights
            weight = np.exp(weight - weight.max())
            weight /= weight.sum()
            shares = [(1 - RAIN["inside"]) / 2, (1 + RAIN["inside"]) / 2]
            ends = np.transpose(
                [weighted_quantiles(day, weight, shares) for day in paths.T]
            )
            rows.append([v.tolist() for v in (weight @ paths, *ends)])
        forecasts.append(
            dict(
                rows=rows,
                rate=rate[shown[n]].tolist(),
                counts=counts[shown[n]].tolist(),
            )
        )

    # a second equation that reads a year, against the sum over all starts and the Gaussian with its mean and spread
    read, usual, _ = taught(jax.random.key(CONFIG["seed"]), year, waves)
    gaps = dict(reader=[], best=[])
    for c in counts[late]:
        each = log_likes(log_rate, c[None], there[:1], False).sum((1, 2)) + log_weights
        exact = jax.nn.logsumexp(each)
        weight = np.exp(each - exact)
        mean = weight @ starts
        spread = np.sqrt(weight @ (starts - mean) ** 2)
        ways = dict(reader=read(jnp.asarray(c), usual), best=(mean, jnp.log(spread)))
        for name, way in ways.items():
            gaps[name].append(float(exact - bound(year, waves, jnp.asarray(c), *way)))
    reader = {
        k: dict(mean=np.mean(v), middle=np.median(v), worst=np.max(v))
        for k, v in gaps.items()
    }
    print(reader, flush=True)
    (FITS / "starts.json").write_text(
        json.dumps(
            dict(
                scores=scores,
                reader=reader,
                days=DAYS,
                read=CONFIG["read"],
                side=side.tolist(),
                fan=fan.tolist(),
                forecasts=forecasts,
            )
        )
    )
