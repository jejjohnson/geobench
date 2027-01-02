"""Tutorial 28.1: one likelihood for when, how big, seen or not and misread. What each part
changes, and a forecast of the windy flights from the calm ones."""

import jax
import jax.numpy as jnp
import numpy as np
from machine import (
    REFERENCE,
    between,
    eyes,
    flights,
    laws,
    line,
    log_read,
    machine,
    save,
    share,
)
from jax.scipy.stats import norm
from scipy.optimize import minimize
from scipy.special import expit, gammaln, ndtr

from geobench.tutorials.settings import read_settings


CONFIG = read_settings(__file__)
PARTS = {  # which of its faults we tell the machine about
    "all": {},
    "reads_right": dict(misread=False),
    "sees_all": dict(hides=False),
    "neither": dict(misread=False, hides=False),
}


def summary(law):
    """The law of the leaks in numbers that one can read."""
    mu, sigma = law["mu"], np.exp(law["spread"])
    mean = np.exp(mu + sigma**2 / 2)
    return dict(
        median=between(np.exp(mu)),
        factor=between(np.exp(sigma)),
        sigma=between(sigma),
        mean=between(mean),
        pace=between(law["pace"]),
        flow=between(law["pace"] * mean / 1000),
        best=np.median(law["best"]),
    )


def uneven(law, eye, record):
    """How much the pace differs between flights: the shape of a gamma law round the mean,
    from the counts that each draw expects."""
    seen = share(
        {k: v[:, None] for k, v in eye.items()},
        law["mu"][:, None],
        np.exp(law["spread"])[:, None],
        record.wind,
    )
    hours = np.asarray(seen) * record.hours * law["pace"][:, None]
    names = np.unique(record.flight)
    expected = np.stack([hours[:, record.flight == f].sum(1) for f in names], 1).mean(0)
    came = np.array([(record.flight[record.strip] == f).sum() for f in names])

    def loss(p):  # a gamma law of paces with mean e^{p₀} and shape e^{p₁}
        a, m = np.exp(p[1]), np.exp(p[0]) * expected
        return -(
            gammaln(came + a)
            - gammaln(a)
            + a * np.log(a / (a + m))
            + came * np.log(m / (a + m))
        ).sum()

    best = minimize(loss, list(CONFIG["uneven"].values()), method="Nelder-Mead")
    return dict(
        expected=expected,
        came=came,
        hours=[record.hours[record.flight == f].sum() for f in names],
        wind=[
            np.exp(np.median(record.wind[record.flight == f])) * REFERENCE
            for f in names
        ],
        shape=float(np.exp(best.x[1])),
    )


def part_read(record):
    """The part of the plumes that have a rate."""
    return np.isfinite(record.logs).mean()


def forecast(law, eye, record, rng, read, shape=None):
    """Made readings for the strips of `record`, one set for each forecast: how many plumes,
    their middle, their mean and the histogram of the part `read` that gets a rate. With
    `shape`, each flight has a pace of its own."""
    edges = np.log(np.geomspace(*CONFIG["bins"][:2], int(CONFIG["bins"][2])))
    n = len(law["mu"])
    out = dict(plumes=[], median=[], mean=[], bars=[])
    names, flight = np.unique(record.flight, return_inverse=True)
    for j in rng.integers(n, size=CONFIG["made"]):
        own = rng.gamma(shape, 1 / shape, len(names)) if shape else np.ones(len(names))
        leaks = rng.poisson(law["pace"][j] * record.hours * own[flight])
        wind = np.repeat(record.wind, leaks)
        z = rng.normal(law["mu"][j], np.exp(law["spread"][j]), len(wind))
        mine = {k: float(v[j]) for k, v in eye.items()}
        far = (z - line(mine, wind)) / np.exp(mine["blur"])
        seen = rng.random(len(z)) < ndtr(far) * expit(mine["ceiling"])
        x = z[seen] + np.exp(mine["misread"]) * rng.normal(size=seen.sum())
        out["plumes"].append(len(x))
        out["median"].append(np.exp(np.median(x)))
        out["mean"].append(np.exp(x).mean())
        out["bars"].append(np.histogram(x, edges, weights=np.full(len(x), read))[0])
    return {k: between(np.array(v)) for k, v in out.items()}


def sizes(law, eye, record):
    """Plumes with a rate that the law expects in a bin of readings, and leaks in a bin of
    sizes that flew by."""
    edges = np.linspace(*np.log(CONFIG["bins"][:2]), int(CONFIG["bins"][2]))
    inside = CONFIG["inside"]
    step = (edges[1] - edges[0]) / inside
    x = edges[0] + (np.arange(inside * (len(edges) - 1)) + 0.5) * step

    def one(args):
        mu, sigma, pace, mine = args
        each = jnp.exp(log_read(mine, mu, sigma, x[:, None], record.wind))
        flown = pace * norm.pdf(x, mu, sigma) * record.hours.sum()
        seen = pace * (each @ record.hours)
        add = lambda v: v.reshape(-1, inside).sum(1) * step
        return add(seen), add(flown)

    every = (law["mu"], np.exp(law["spread"]), law["pace"], dict(eye))
    seen, flown = jax.lax.map(one, jax.tree.map(jnp.asarray, every), batch_size=50)
    return dict(
        seen=between(np.asarray(seen)) * part_read(record),
        flown=between(np.asarray(flown)),
    )


def story(law, eye, rng):
    """Leaks of our own on a clock that runs while the aircraft flies, with the luck of each
    at being seen and misread, so that the page can change the wind."""
    how = CONFIG["story"]
    n = rng.poisson(np.median(law["pace"]) * how["hours"])
    return dict(
        hours=how["hours"],
        when=np.sort(rng.uniform(0, how["hours"], n)),
        size=rng.normal(np.median(law["mu"]), np.exp(np.median(law["spread"])), n),
        luck=rng.random(n),
        slip=rng.normal(size=n),
        eye={k: float(np.median(v)) for k, v in eye.items()},
        law={k: float(np.median(law[k])) for k in ("mu", "spread", "pace")},
    )


def came(record):
    edges = np.log(np.geomspace(*CONFIG["bins"][:2], int(CONFIG["bins"][2])))
    x = record.logs[np.isfinite(record.logs)]
    return dict(
        plumes=len(record.logs),
        rated=len(x),
        strips=len(record.hours),
        hours=record.hours.sum(),
        median=np.exp(np.median(x)),
        mean=np.exp(x).mean(),
        bars=np.histogram(x, edges)[0],
    )


if __name__ == "__main__":
    jax.config.update("jax_enable_x64", True)
    rng = np.random.default_rng(CONFIG["seed"])
    keys = iter(jax.random.split(jax.random.key(CONFIG["seed"]), 20))
    everything, eye = flights(), eyes()
    calm = np.exp(everything.wind) * REFERENCE < CONFIG["calm"]
    sides = dict(calm=everything.only(calm), windy=everything.only(~calm))
    parts, tests = {}, {}
    for name, without in PARTS.items():
        view = machine(eye, **without)
        parts[name] = summary(laws(view, everything, next(keys)))
    for learn, test in (("calm", "windy"),):
        tests[test] = dict(came=came(sides[test]))
        for name in ("all", "sees_all"):
            view = machine(eye, **PARTS[name])
            law = laws(view, sides[learn], next(keys))
            shape = uneven(law, view, sides[learn])["shape"]
            read = part_read(sides[learn])
            tests[test][name] = dict(
                law=summary(law),
                shape=shape,
                one_pace=forecast(law, view, sides[test], rng, read),
                own_pace=forecast(law, view, sides[test], rng, read, shape),
            )
    law = laws(eye, everything, next(keys))
    out = dict(
        calm=CONFIG["calm"],
        parts=parts,
        tests=tests,
        flights=uneven(law, eye, everything),
    )
    out["edges"] = np.geomspace(*CONFIG["bins"][:2], int(CONFIG["bins"][2]))
    out["came"] = came(everything)
    out["sizes"] = sizes(law, eye, everything)
    out["story"] = story(law, eye, np.random.default_rng(CONFIG["story"]["seed"]))
    save("thinned", out)
