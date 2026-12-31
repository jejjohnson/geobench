"""The fits of tutorial 12.1: a GEV at every station by itself, and how much of the map is noise."""

import json
import time

import jax
import jax.numpy as jnp
import numpy as np
import numpyro
import numpyro.distributions as dist
from group import nuts, packed, write  # first: it asks jax for one device per chain
from network import (
    ALONE,
    CONFIG as NETWORK,
    HERE,
    Group,
    alone,
    climb_all,
    coastal,
    curves,
    law,
    level,
    made_up,
    neighbours,
    stations,
    told,
)

from geobench.tutorials.settings import read_settings


CONFIG = read_settings(__file__)
NAMES = ("location", "relative", "shape", "level")


def four(v):
    """What the page maps, on the last axis: location in mm, scale over location, shape, and the return level in mm."""
    place, width, shape = (np.asarray(q) for q in law(v))
    return np.stack([place, width / place, shape, level(v)], -1)


def alike(a, b):
    """The correlation of two maps of each number; those that are positive are compared by their logarithm."""
    a, b = (
        [np.log(q[:, 0]), np.log(q[:, 1]), q[:, 2], np.log(q[:, 3])] for q in (a, b)
    )
    return [float(np.corrcoef(p, q)[0, 1]) for p, q in zip(a, b, strict=True)]


def plain(y, seen):
    """One GEV per station in millimetres, with the priors of tutorial 1.1 in the units of rain."""
    with numpyro.plate("stations", len(y)):
        location = numpyro.sample(
            "location", dist.Normal(CONFIG["plain"][0], CONFIG["plain"][1])
        )
        scale = numpyro.sample("scale", dist.HalfNormal(CONFIG["plain"][1]))
        shape = numpyro.sample("shape", dist.Normal(0.0, ALONE.spread[2]))
    write((location[:, None], scale[:, None], shape[:, None]), y, seen)


def relative(y, seen):
    """The same with the logarithms of the location and of the scale over the location."""
    with numpyro.plate("stations", len(y)):
        v = numpyro.sample("v", dist.Normal(ALONE.centre, ALONE.spread).to_event(1))
    write(law(v[:, None]), y, seen)


def chains(model, y, first):
    """NUTS for all stations at once: draws, how many steps diverged, and the seconds."""
    fill, seen = packed(y)
    run = nuts(model, first)
    start = time.time()
    run.run(jax.random.PRNGKey(CONFIG["seed"]), jnp.asarray(fill), jnp.asarray(seen))
    failed = np.asarray(run.get_extra_fields()["diverging"])
    return run.get_samples(), dict(
        failed=float(failed.mean()), seconds=time.time() - start
    )


def tops(y):
    return np.asarray(climb_all(jnp.asarray(y), ALONE)[0])


if __name__ == "__main__":
    where, years, y = stations()
    rng, seed = np.random.default_rng(CONFIG["seed"]), CONFIG["seed"]
    seen, (near, far) = np.isfinite(y), neighbours(where)
    numbers = alone(y, seed)
    draws = four(numbers)
    ranges = told(draws)  # (station, number, median and ends)
    middle = ranges[..., 0]
    out = dict(
        years=years.tolist(),
        count=where.years.tolist(),
        **{k: where[k].tolist() for k in ("name", "lat", "lon", "altitude")},
        coastal=coastal(where).tolist(),
        curves=curves(numbers),
        ranges={k: ranges[:, i].tolist() for i, k in enumerate(NAMES)},
        neighbours=dict(
            km=float(np.median(far)),
            alike=dict(zip(NAMES, alike(middle, middle[near]), strict=True)),
            level=np.exp(
                np.quantile(np.abs(np.log(middle[:, 3] / middle[near, 3])), [0.5, 0.9])
            ).tolist(),
        ),
    )

    # the same by NUTS, all stations in one chain
    v = np.median(numbers, 0)
    first = {
        k: jnp.asarray(q)
        for k, q in zip(
            ("location", "scale", "shape"), law(jnp.asarray(v)), strict=True
        )
    }
    _, out["plain"] = chains(plain, y, first)
    s, out["nuts"] = chains(relative, y, dict(v=jnp.asarray(v)))
    out["nuts"]["off"] = float(np.abs(np.median(np.asarray(s["v"]), 0) - v)[:, 2].max())
    print("NUTS", out["plain"], out["nuts"])

    # the spread of a map, and how unsure a station is: in logarithms, but for the shape
    logs = np.log(np.where(np.arange(4) == 2, 1.0, draws))
    logs[..., 2] = draws[..., 2]
    out["spread"] = dict(zip(NAMES, np.median(logs, 0).std(0).tolist(), strict=True))
    out["unsure"] = dict(zip(NAMES, logs.std(0).mean(0).tolist(), strict=True))
    out["wide"] = float(np.median(ranges[:, 3, 2] / ranges[:, 3, 1]))
    for k in NAMES:
        print(
            k,
            "spread",
            round(out["spread"][k], 3),
            "unsure",
            round(out["unsure"][k], 3),
        )
    # the same with one number known
    out["known"] = {}
    for i, k in enumerate(NAMES[:3]):
        sure = lambda j, i=i: Group(
            ALONE.centre.at[i].set(np.median(numbers[:, j, i])),
            ALONE.spread.at[i].set(CONFIG["sure"]),
        )
        ends = [told(level(alone(y[[j]], seed, sure(j))))[0] for j in range(len(y))]
        out["known"][k] = float(np.median([high / low for _, low, high in ends]))
    print(
        "upper over lower end of the level",
        out["wide"],
        "with one number known",
        out["known"],
    )

    # two halves of the years, at random, and every second year for the figure
    order = np.cumsum(seen, 1) % 2 == 0
    halves = [np.where(order, y, np.nan), np.where(~order, y, np.nan)]
    first, second = (
        np.median(four(alone(q, seed + i + 1)), 0) for i, q in enumerate(halves)
    )
    out["halves"] = {
        k: np.stack([first[:, i], second[:, i]], 1).tolist()
        for i, k in enumerate(NAMES)
    }
    found = [alike(first, second)]
    for _ in range(CONFIG["splits"]):
        rank = np.argsort(np.argsort(np.where(seen, rng.random(y.shape), 2.0), 1), 1)
        order = rank < where.years.to_numpy()[:, None] // 2
        a, b = (four(tops(np.where(k, y, np.nan))) for k in (order, seen & ~order))
        found.append(alike(a, b))
    found = np.array(found)
    out["alike"] = dict(
        shown=dict(zip(NAMES, found[0].tolist(), strict=True)),
        mean=dict(zip(NAMES, found[1:].mean(0).tolist(), strict=True)),
        least=dict(zip(NAMES, found[1:].min(0).tolist(), strict=True)),
        most=dict(zip(NAMES, found[1:].max(0).tolist(), strict=True)),
    )
    # the part of a map's variance that would come back from as many new years (Spearman and Brown)
    out["real"] = {k: 2 * r / (1 + r) for k, r in out["alike"]["mean"].items()}
    apart = lambda q: float(
        np.mean((q[:, None, 1] > q[None, :, 2]) | (q[:, None, 2] < q[None, :, 1]))
    )
    out["apart"] = {
        k: apart(ranges[:, i]) * len(y) / (len(y) - 1) for i, k in enumerate(NAMES)
    }
    print("comes back", out["real"], "pairs that differ", out["apart"])
    print("halves", out["alike"], "neighbours", out["neighbours"])

    # networks in which every station has the same shape
    v = np.median(numbers, 0)
    v[:, 2] = CONFIG["same"]
    real = tops(y)[:, 2]
    fake = np.array([tops(made_up(v, y, rng))[:, 2] for _ in range(CONFIG["networks"])])
    by_side = lambda q: float(np.corrcoef(q, q[near])[0, 1])
    size, side = fake.std(1), np.array([by_side(q) for q in fake])
    out["worlds"] = dict(
        same=CONFIG["same"],
        real=real.tolist(),
        fake=fake[: CONFIG["shown"]].tolist(),
        size=dict(
            real=float(real.std()), fake=np.quantile(size, NETWORK["ends"]).tolist()
        ),
        chance=float((size >= real.std()).mean()),
        side=dict(real=by_side(real), fake=np.quantile(side, NETWORK["ends"]).tolist()),
        heavy=dict(
            above=CONFIG["heavy"],
            real=float((real > CONFIG["heavy"]).mean()),
            fake=float((fake > CONFIG["heavy"]).mean()),
        ),
    )
    print(
        "one shape for all: spread",
        out["worlds"]["size"],
        out["worlds"]["chance"],
        out["worlds"]["side"],
        out["worlds"]["heavy"],
    )

    (HERE / "fits/one_by_one.json").write_text(json.dumps(out))
