"""Tutorial 28.5: does the machine give back what we put in, as often as it says? Rank tests
on made campaigns, machines with a fault, other priors, and then the real flights."""

import json

import jax
import jax.numpy as jnp
import numpy as np
from fit_pairs import log_seen as log_looks
from grids import cells, draw, log_seen, log_sizes, looked
from jax.scipy.stats import norm
from machine import (
    HERE,
    RANGE,
    between,
    chance,
    eyes,
    flights,
    log_prior,
    log_read,
    machine,
    save,
)
from scipy.stats import chisquare

from geobench.tutorials.settings import read_settings


CONFIG = read_settings(__file__)
FINE, GRID = cells("fine"), cells("wide")
NAMES = ("middle", "spread", "pace", "average", "flow")


def log_read_by_reading(eye, mu, sigma, x, wind):
    """The wrong story that the camera sees a leak by its reading and not by its size."""
    wide = jnp.hypot(sigma, jnp.exp(eye["misread"]))
    sees = log_looks(eye, x, wind)
    return norm.logpdf(x, mu, wide) + sees


def campaign(key, eye, sky, room):
    """One made campaign: leaks from a law out of the prior, seen and misread. Its table has
    room for so many leaks."""
    k = jax.random.split(key, 7)
    pace = CONFIG["pace"]
    mu = CONFIG["priors"]["mu"][0] + CONFIG["priors"]["mu"][1] * jax.random.normal(k[0])
    spread = CONFIG["priors"]["spread"][0] + CONFIG["priors"]["spread"][
        1
    ] * jax.random.normal(k[1])
    each = pace["mean"] * jax.random.gamma(k[2], pace["shape"]) / pace["shape"]
    # leaks on a clock that runs while the aircraft flies, until all the room is taken
    own = sky["own"](jax.random.fold_in(key, 1))
    until = jnp.cumsum(each * own * sky["hours"])
    when = jnp.cumsum(jax.random.exponential(k[3], (room,)))
    strip = jnp.searchsorted(until, when)
    real = strip < len(until)
    wind = sky["wind"][jnp.minimum(strip, len(until) - 1)]
    z = mu + jnp.exp(spread) * jax.random.normal(k[4], (room,))
    seen = real & (jax.random.uniform(k[5], (room,)) < chance(eye, z, wind))
    x = z + jnp.exp(eye["misread"]) * jax.random.normal(k[6], (room,))
    return dict(mu=mu, spread=spread, pace=each), x, wind, seen, real.all()


def numbers(mu, spread, pace):
    average = mu + jnp.exp(2 * spread) / 2
    return jnp.stack([mu, spread, jnp.log(pace), average, average + jnp.log(pace)])


def judge(key, world, eye, sky, read=log_read, width=1.0, room=None):
    """The ranks of the true numbers among the machine's draws, a row for each made campaign.
    `world` draws the eye with which the campaign is flown, `eye` is what the machine
    believes."""
    prior = log_prior(FINE._asdict(), CONFIG["priors"])
    a, b = CONFIG["pace"]["shape"], CONFIG["pace"]["shape"] / CONFIG["pace"]["mean"]
    exposure = b + looked(FINE, eye, sky["wind"], sky["hours"])

    def one(key):
        k1, k2, k3, k4 = jax.random.split(key, 4)
        truth, x, wind, seen, full = campaign(
            k1, world(k4), sky, room or CONFIG["room"]
        )
        n = seen.sum()
        # the pace is summed over its gamma law
        fit = (
            log_sizes(FINE, eye, x, wind, seen, read)
            + prior
            - (a + n) * jnp.log(exposure)
        )
        mu, spread, cell = draw(FINE, k2, fit, CONFIG["draws"])
        pace = jax.random.gamma(k3, a + n, (CONFIG["draws"],)) / exposure[cell]
        draws = numbers(mu, spread, pace)
        middle = draws.mean(1, keepdims=True)
        draws = middle + width * (draws - middle)
        true = numbers(truth["mu"], truth["spread"], truth["pace"])
        ends = jnp.quantile(draws, jnp.array(RANGE), axis=1)
        return (draws < true[:, None]).sum(1), draws.mean(1) - true, n, full, ends, true

    keys = jax.random.split(key, CONFIG["records"])
    found = jax.jit(lambda k: jax.lax.map(one, k, batch_size=8))(keys)
    assert room or not found[3].any(), "a made campaign had no room for all its leaks"
    return [np.asarray(v) for v in found]


def report(found):
    """Bars of the ranks, how uneven they are, and how often ranges hold the truth."""
    ranks, off, n, full, ends, true = found
    draws, bins = CONFIG["draws"], CONFIG["bins"]
    out = dict(plumes=between(n), full=int(full.sum()), numbers={})
    for i, name in enumerate(NAMES):
        bars = np.histogram(ranks[:, i], bins, (-0.5, draws + 0.5))[0]
        uneven, p = chisquare(bars)
        place = (ranks[:, i] + 0.5) / (draws + 1)
        out["numbers"][name] = dict(
            bars=bars,
            chi2=uneven,
            p=p,
            off=float(np.exp(np.median(off[:, i]))),
            holds=[
                float((np.abs(place - 0.5) < v / 2).mean()) for v in CONFIG["levels"]
            ],
        )
    k = NAMES.index("average")
    first = slice(CONFIG["shown"])
    out["first"] = dict(
        ends=np.exp(ends[first, :, k]),
        true=np.exp(true[first, k]),
        plumes=n[first],
        rank=ranks[first, k],
    )
    return out


def swap(record, eye, key):
    """The average leak under other priors, from the first few plumes of a random order."""
    rated = np.isfinite(record.logs)
    logs, wind = record.logs[rated], record.wind[record.strip[rated]]
    order = np.random.default_rng(CONFIG["seed"]).permutation(len(logs))
    out = {}
    for name, priors in CONFIG["swap"]["priors"].items():
        prior = log_prior(GRID._asdict(), priors)
        mu, s, _ = draw(GRID, key, prior, CONFIG["swap"]["draws"])
        out[name] = [
            dict(
                plumes=0,
                mean=between(np.exp(mu + jnp.exp(2 * s) / 2)),
                median=between(np.exp(mu)),
            )
        ]
        for n in CONFIG["swap"]["plumes"]:
            mine = order[:n]
            w, count = np.unique(wind[mine], return_counts=True)
            x, u = jnp.asarray(logs[mine]), jnp.asarray(wind[mine])
            fit = log_sizes(GRID, eye, x, u, jnp.ones(len(mine), bool)) + prior
            fit = fit - log_seen(GRID, eye, jnp.asarray(w), jnp.asarray(count, float))
            mu, s, _ = draw(GRID, key, fit, CONFIG["swap"]["draws"])
            out[name].append(
                dict(
                    plumes=len(mine),
                    mean=between(np.exp(mu + jnp.exp(2 * s) / 2)),
                    median=between(np.exp(mu)),
                )
            )
    return out


if __name__ == "__main__":
    jax.config.update("jax_enable_x64", True)
    record, known = flights(), eyes()
    middle = {k: jnp.median(v) for k, v in known.items()}
    mine = np.arange(len(record.hours)) % CONFIG["every"] == 0
    names, flight = np.unique(record.flight[mine], return_inverse=True)
    sky = dict(
        wind=jnp.asarray(record.wind[mine]),
        hours=jnp.asarray(record.hours[mine]),
        own=lambda key: jnp.ones(len(flight)),
    )
    uneven = json.loads((HERE / "fits/thinned.json").read_text())["flights"]["shape"]
    restless = dict(
        sky,
        own=lambda key: (jax.random.gamma(key, uneven, (len(names),)) / uneven)[flight],
    )
    same = lambda key: middle
    drawn = lambda key: {
        k: v[jax.random.randint(key, (), 0, len(v))] for k, v in known.items()
    }
    high = dict(middle, half=middle["half"] + jnp.log(CONFIG["wrong_line"]))
    runs = dict(
        right=dict(world=same, eye=middle, sky=sky),
        reads_right=dict(world=same, eye=machine(middle, misread=False), sky=sky),
        sees_all=dict(world=same, eye=machine(middle, hides=False), sky=sky),
        by_reading=dict(world=same, eye=middle, sky=sky, read=log_read_by_reading),
        high_line=dict(world=same, eye=high, sky=sky),
        too_sure=dict(world=same, eye=middle, sky=sky, width=CONFIG["too_sure"]),
        eye_unknown=dict(world=drawn, eye=middle, sky=sky),
        flights_differ=dict(world=same, eye=middle, sky=restless),
        short_table=dict(world=same, eye=middle, sky=sky, room=CONFIG["short_table"]),
    )
    keys = jax.random.split(jax.random.key(CONFIG["seed"]), len(runs) + 1)
    out = dict(
        hours=float(sky["hours"].sum()),
        records=CONFIG["records"],
        draws=CONFIG["draws"],
        levels=CONFIG["levels"],
        runs={
            name: report(judge(key, **how))
            for key, (name, how) in zip(keys, runs.items(), strict=False)
        },
        swap=swap(record, middle, keys[-1]),
    )
    save("trust", out)
    for k, v in out["runs"].items():
        print(k, v["plumes"], "full", v["full"])
        for n, a in v["numbers"].items():
            print(
                "   ",
                n,
                a["bars"].tolist(),
                f"chi2 {a['chi2']:.0f} p {a['p']:.3f} off {a['off']:.2f} 50% {a['holds'][4]:.2f} 90% {a['holds'][8]:.2f}",
            )
    for k, v in out["swap"].items():
        print(
            k,
            [
                (
                    a["plumes"],
                    np.round(a["mean"]).tolist(),
                    np.round(a["median"]).tolist(),
                )
                for a in v
            ],
        )
