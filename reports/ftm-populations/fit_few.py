"""Tutorial 28.2: which law the sizes of the leaks follow, who makes the gas, and what the
flights can't tell, with a laser survey of the same basin beside them."""

import jax
import jax.numpy as jnp
import numpy as np
from fit_thinned import CONFIG as THINNED
from jax.flatten_util import ravel_pytree
from jax.scipy.stats import norm
from machine import (
    RANGE,
    Record,
    between,
    chance,
    eyes,
    flights,
    laser,
    log_prior,
    newton,
    save,
)
from scipy.stats import beta, norm as normal

from geobench.tutorials.settings import read_settings


CONFIG = read_settings(__file__)
LOW, HIGH, POINTS = CONFIG["grid"]
GRID = np.linspace(np.log(LOW), np.log(HIGH), int(POINTS))
STEP = GRID[1] - GRID[0]
EDGES = np.log(np.geomspace(*THINNED["bins"][:2], int(THINNED["bins"][2])))


def power(begins):
    """A share above q that falls as q^(−α), from a smallest leak on."""

    def law(q):
        return jnp.where(np.log(begins) <= GRID, -jnp.exp(q["slope"]) * GRID, -1e9)

    return law


def splice(q):
    sigma = jnp.exp(q["spread"])
    body = norm.logpdf(GRID, q["mu"], sigma)
    tail = norm.logpdf(q["joint"], q["mu"], sigma) - jnp.exp(q["slope"]) * (
        GRID - q["joint"]
    )
    return jnp.where(q["joint"] > GRID, body, tail)


def mixture(q):
    part = q["part"]
    return jnp.logaddexp(
        jax.nn.log_sigmoid(part) + norm.logpdf(GRID, q["mu"], jnp.exp(q["spread"])),
        jax.nn.log_sigmoid(-part)
        + norm.logpdf(GRID, q["mu"] + jnp.exp(q["apart"]), jnp.exp(q["spread_too"])),
    )


def weibull(q):
    t = jnp.exp(q["shape"]) * (GRID - q["scale"])
    return t - jnp.exp(t)


# ln of the density of ln(rate) on the grid, up to a constant: `pieces` norms them all in the
# same way. The marks of `plumax.population` are laws of the rate and bring norms of their own.
LAWS = dict(
    lognormal=lambda q: norm.logpdf(GRID, q["mu"], jnp.exp(q["spread"])),
    weibull=weibull,
    power_10=power(CONFIG["starts"]["power_10"]),
    power_50=power(CONFIG["starts"]["power_50"]),
    splice=splice,
    mixture=mixture,
)


def pieces(log_density):
    """The part of all leaks in each cell of the grid."""
    return jax.nn.softmax(log_density)


def seen_sizes(f, eye, record):
    """For each rated plume, ln of the density of its reading among the plumes that are seen
    in its wind."""
    wind = record.wind[record.strip][:, None]
    sees = chance(eye, GRID, wind)
    reads = norm.pdf(record.logs[:, None], GRID, jnp.exp(eye["misread"]))
    return jnp.log((sees * reads) @ f) - jnp.log(sees @ f)


def fits(name, eyes, record, weights):
    """The best law for each eye and each set of weights of the plumes, and how well it then
    fits every plume."""
    priors = CONFIG["priors"][name]
    x0, by_name = ravel_pytree({k: float(v[0]) for k, v in priors.items()})
    winds = jnp.unique(record.wind)
    of = jnp.searchsorted(winds, record.wind[record.strip])

    def one(args):
        eye, weight = args
        sees = chance(eye, GRID, winds[:, None])
        reads = norm.pdf(record.logs[:, None], GRID, jnp.exp(eye["misread"]))
        both = sees[of] * reads

        def each(x):
            f = pieces(LAWS[name](by_name(x)))
            return jnp.log(both @ f) - jnp.log(sees @ f)[of]

        x = newton(lambda x: -(weight @ each(x)) - log_prior(by_name(x), priors), x0)
        return pieces(LAWS[name](by_name(x))), each(x), by_name(x)

    return jax.jit(lambda a: jax.lax.map(one, a, batch_size=10))((eyes, weights))


def who_makes_the_gas(f):
    """Shares of the gas, for each floor under which a leak isn't counted."""
    rate = np.exp(GRID)
    gas = f * rate / (f * rate).sum(-1, keepdims=True)
    out = dict(
        median=np.array([rate[(c < 0.5).sum()] for c in f.cumsum(-1)]),
        mean=(f * rate).sum(-1),
        small=gas[:, rate < CONFIG["sizes"][0]].sum(-1),
        large=gas[:, rate >= CONFIG["sizes"][1]].sum(-1),
    )
    top = []
    for floor in CONFIG["floors"]:
        above = rate >= floor * 0.999
        # from the largest leak down: the part of the leaks, and of their gas
        n = f[:, above][:, ::-1].cumsum(-1)
        g = gas[:, above][:, ::-1].cumsum(-1)
        top.append(
            [
                np.interp(CONFIG["parts"], a / a[-1], b / b[-1])
                for a, b in zip(n, g, strict=True)
            ]
        )
    return {k: between(v) for k, v in out.items()} | dict(
        top=between(np.array(top).transpose(1, 0, 2)).transpose(1, 0, 2)
    )


def expected_bars(f, eye, record):
    """How many plumes read how much, if the plumes of each strip are as many as came."""
    sees = np.asarray(chance(eye, GRID, record.wind[record.strip][:, None]))
    part = sees * f / (sees @ f)[:, None]
    spread = np.exp(float(eye["misread"]))
    up = normal.cdf((EDGES[:, None] - GRID) / spread)
    return (part @ np.diff(up, axis=0).T).sum(0)


def readings_from(sizes, eye, record):
    """How many readings of each size the camera should have, for leaks of these sizes: some
    are missed, and the others misread."""
    z = np.log(sizes)
    sees = np.asarray(chance(eye, z, record.wind[:, None])).T @ record.hours
    up = normal.cdf(
        (np.log(CONFIG["ratio"]["bins"])[:, None] - z) / np.exp(eye["misread"])
    )
    return np.diff(up, axis=0) @ sees


if __name__ == "__main__":
    jax.config.update("jax_enable_x64", True)
    rng = np.random.default_rng(CONFIG["seed"])
    whole = flights()
    rated = np.isfinite(whole.logs)
    record = whole._replace(logs=whole.logs[rated], strip=whole.strip[rated])
    flight = record.flight[record.strip]
    names = np.unique(flight)
    draws = eyes()
    middle = {k: jnp.median(v) for k, v in draws.items()}
    # for each flight, the eye that hasn't seen its looks
    blind = [
        {k: jnp.median(v) for k, v in eyes(without=name).items()} for name in names
    ]
    # round 0: everything. Then each flight hidden. Then sets of flights drawn again, each
    # with an eye of its own.
    hidden = (flight != names[:, None]).astype(float)
    n = CONFIG["redrawn"]
    times = rng.multinomial(len(names), np.full(len(names), 1 / len(names)), size=n)
    weights = np.r_[
        np.ones((1, len(flight))), hidden, times[:, np.searchsorted(names, flight)]
    ]
    which = rng.integers(len(draws["half"]), size=n)
    seen_by = {
        k: jnp.r_[middle[k], jnp.stack([b[k] for b in blind]), v[which]]
        for k, v in draws.items()
    }
    data = Record(*(jnp.asarray(v) for v in record))
    out, scores = {}, {}
    for name in LAWS:
        f, each, best = (
            jax.tree.map(np.asarray, v)
            for v in fits(name, seen_by, data, jnp.asarray(weights))
        )
        score = np.array([each[1 + i][flight == k].sum() for i, k in enumerate(names)])
        scores[name] = score
        out[name] = dict(
            best={k: float(v[0]) for k, v in best.items()},
            nats=each[0].sum(),
            hidden=score.sum(),
            gas=who_makes_the_gas(np.r_[f[:1], f[1 + len(names) :]]),
            density=f[0] / STEP,
            band=between(f[1 + len(names) :] / STEP),
            bars=expected_bars(f[0], middle, record),
        )
    found = laser()
    f = normal.pdf(GRID[:, None], np.log(found), CONFIG["laser"]["smooth"]).sum(1)
    f = f / f.sum()
    each = np.asarray(seen_sizes(f, middle, data))
    scores["laser"] = np.array(
        [
            np.asarray(seen_sizes(f, eye, data))[flight == k].sum()
            for eye, k in zip(blind, names, strict=True)
        ]
    )
    gas = who_makes_the_gas(f[None])
    out["laser"] = dict(
        nats=each.sum(),
        hidden=scores["laser"].sum(),
        gas=gas,
        density=f / STEP,
        bars=expected_bars(f, middle, record),
    )
    # an eye that would make the laser's law fit
    priors = CONFIG["laser_eye"]
    x0, by_name = ravel_pytree({k: float(v[0]) for k, v in priors.items()})
    loss = lambda x: (
        -seen_sizes(f, dict(middle, **by_name(x)), data).sum()
        - log_prior(by_name(x), priors)
    )
    other = by_name(jax.jit(lambda x: newton(loss, x))(x0))
    worse = dict(middle, **other)
    nats = float(seen_sizes(f, worse, data).sum())
    out["laser"]["eye"] = dict(
        half=float(np.exp(other["half"])),
        blur=float(np.exp(other["blur"])),
        nats=nats,
        bars=expected_bars(f, worse, record),
    )
    drawn = rng.integers(len(names), size=(CONFIG["resampled"], len(names)))
    for name, v in out.items():
        v["gain"] = between((scores[name] - scores["lognormal"])[drawn].sum(1))
    size = np.exp(record.logs)
    edges = np.array(CONFIG["ratio"]["bins"])
    came, there = (np.histogram(v, edges)[0] for v in (size, found))
    low, high = CONFIG["ratio"]["level"]
    flat = (edges[:-1] >= low) & (edges[1:] <= high)
    level = came[flat].sum() / there[flat].sum()
    # a part of two counts, with Jeffreys' prior
    drawn = [beta.ppf(t, came + 0.5, there + 0.5) for t in (RANGE[0], RANGE[-1])]
    should = np.array(
        [
            readings_from(found, {k: float(v[j]) for k, v in draws.items()}, record)
            for j in range(len(draws["half"]))
        ]
    )
    should = should / there / (should[:, flat].sum(1) / there[flat].sum())[:, None]
    middle_eye = np.asarray(chance(middle, GRID, record.wind[:, None]))
    largest = lambda v, p: np.sort(v)[::-1][: round(p * len(v))].sum() / v.sum()
    save(
        "few",
        dict(
            rates=np.exp(GRID),
            edges=np.exp(EDGES),
            came=np.histogram(record.logs, EDGES)[0],
            plumes=len(size),
            parts=CONFIG["parts"],
            floors=CONFIG["floors"],
            laws=out,
            readings=[largest(size, p) for p in CONFIG["parts"]],
            laser=dict(
                facilities=len(found),
                visited=CONFIG["laser"]["visited"],
                total=found.sum() / 1000,
                median=np.median(found),
                mean=found.mean(),
                largest=found[0],
                top=[largest(found, p) for p in CONFIG["parts"]],
                small=found[found < CONFIG["sizes"][0]].sum() / found.sum(),
                large=found[found >= CONFIG["sizes"][1]].sum() / found.sum(),
                spread=np.log(found).std(),
                sorted=found[:: max(1, len(found) // CONFIG["shown"])],
            ),
            ratio=dict(
                edges=edges,
                plane=came,
                laser=there,
                ratio=came / there / level,
                should=between(should),
                # of two counts, and with the level held fixed
                low=drawn[0] / (1 - drawn[0]) / level,
                high=drawn[1] / (1 - drawn[1]) / level,
            ),
            eye=(middle_eye * record.hours[:, None]).sum(0) / record.hours.sum(),
        ),
    )
    for k, v in out.items():
        g = v["gas"]
        print(
            f"{k:10s} {v['nats']:9.1f} hidden {v['hidden']:9.1f} gain {np.round(v['gain'], 1)} median {np.round(g['median'])} mean {np.round(g['mean'])} small {np.round(g['small'], 2)} large {np.round(g['large'], 2)} top5 {np.round(g['top'][:, 2], 2).tolist()}"
        )
    print("laser eye", {k: v for k, v in out["laser"]["eye"].items() if k != "bars"})
    print(
        edges,
        came,
        there,
        (came / there / level).round(2),
        (drawn[0] / (1 - drawn[0]) / level).round(2),
        (drawn[1] / (1 - drawn[1]) / level).round(2),
    )
    print(
        [round(largest(size, p), 3) for p in CONFIG["parts"]],
        [round(largest(found, p), 3) for p in CONFIG["parts"]],
    )
