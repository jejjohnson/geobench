"""Checks of chapter 20: the numbers of the pages by a second way. Run by hand, a minute."""

import itertools
import json
import time

import jax
import jax.numpy as jnp
import numpy as np
from chain import described, filtered, sources_of, start, told
from fit_schedule import YEAR, coverage, flights
from looks import HERE, all_looks, panel
from pyrox_xtreme.point_processes.operators import (
    HomogeneousPoissonProcess,
    ScheduleRetention,
    ThinningProcess,
)


def timed(q, looks):
    """One pass over all sources: together, and one after the other   [ms]."""
    source = jax.tree.map(lambda a: a[0], sources_of(q))
    given = told(q, looks)

    def one(t, e, m):
        return filtered(source, t, e, m)[0]

    together, alone = jax.jit(jax.vmap(one)), jax.jit(one)
    rows = [
        tuple(a[i] for a in (given.days, given.given, given.real))
        for i in range(len(given.days))
    ]
    together(given.days, given.given, given.real).block_until_ready()
    alone(*rows[0]).block_until_ready()
    taken = {"together": [], "alone": []}
    for _ in range(5):
        begin = time.perf_counter()
        together(given.days, given.given, given.real).block_until_ready()
        middle = time.perf_counter()
        for row in rows:
            alone(*row).block_until_ready()
        taken["together"].append(1e3 * (middle - begin))
        taken["alone"].append(1e3 * (time.perf_counter() - middle))
    return {k: float(np.median(v)) for k, v in taken.items()}


jax.config.update("jax_enable_x64", True)
rng = np.random.default_rng(0)
pairs = json.loads((HERE / "fits/pairs.json").read_text())
kinds = json.loads((HERE / "fits/kinds.json").read_text())
schedule = json.loads((HERE / "fits/schedule.json").read_text())

# thinning: pyrox-xtreme's likelihood against the one by hand, and against made events
days, cloud = np.array([1.0, 4.0, 6.0]), np.array([0.2, 0.5, 0.0])
keep = ScheduleRetention(days, cloud, 2.5)
times, rate, until = jnp.array([0.7, 2.0, 5.5]), 0.8, 10.0
process = ThinningProcess(HomogeneousPoissonProcess(jnp.asarray(rate), until), keep)
found = float(process.log_prob(times, jnp.ones(3, bool)))
grid = (np.arange(1_000_000) + 0.5) * until / 1_000_000
chance = np.array(
    [
        1 - np.prod(np.where((days >= t) & (days <= t + 2.5), cloud, 1.0))
        for t in np.asarray(times)
    ]
)
through = float(np.asarray(keep(jnp.asarray(grid))).mean() * until)
print("a thinned process", found, np.log(rate * chance).sum() - rate * through)
assert np.isclose(found, np.log(rate * chance).sum() - rate * through, atol=1e-4)

# the filter: the same likelihood by summing over every path of a source with one level pair
q = start(1) | dict(duty=jnp.array([0.3]), pace=jnp.array([-0.5]))
looks = panel(all_looks())
few = jax.tree.map(lambda a: a[:1, :4], looks)
given = told(q, few)
chain = jax.tree.map(lambda a: a[0], sources_of(q))
total, _ = filtered(chain, given.days[0], given.given[0], given.real[0])
first, move = (
    np.asarray(chain.stationary_state_probs()),
    [np.asarray(chain.transition_matrix(d)) for d in np.diff(few.days[0])],
)
say = np.asarray(given.given[0])
paths = 0.0
for path in itertools.product(range(len(first)), repeat=4):
    p = first[path[0]] * say[0, path[0]]
    for k in range(1, 4):
        p *= move[k - 1][path[k - 1], path[k]] * say[k, path[k]]
    paths += p
print("the filter", float(total), np.log(paths))
assert np.isclose(float(total), np.log(paths))

# the pairs: made leaks, seen by a line, against the share on the page (2, 4 and 8 m/s)
line = {k: v[1] for k, v in pairs["line"].items()}
law = pairs["seen"]["hiding"]["law"]
leaks = rng.normal(law["mu"][1], np.exp(law["spread"][1]), 1_000_000)
for wind, share in zip((2.0, 4.0, 8.0), pairs["seen"]["hiding"]["share"], strict=True):
    half = line["half"] + line["power"] * np.log(wind / 3.0)
    seen = leaks > half + np.exp(line["blur"]) * rng.normal(size=len(leaks))
    seen &= rng.random(len(leaks)) < pairs["ceiling"][1]
    print(f"seen at {wind:g} m/s", seen.mean(), share)
    assert abs(seen.mean() - share[1]) < 0.02

# the schedule: made events of one length against the sum over pieces
raw = json.loads((HERE / "data/overpasses.json").read_text())
one = flights(raw["sentinel2"])
for length in (0.5, 3.0, 12.0):
    begin = rng.uniform(0, YEAR, 40_000)
    clear = rng.random((len(begin), len(one[0]))) > one[1]
    over = (one[0] >= begin[:, None]) & (one[0] <= begin[:, None] + length)
    share = (clear & over).any(1).mean()
    print(f"events of {length:g} days", share, coverage(one, [length])[0])
    assert abs(share - coverage(one, [length])[0]) < 0.01

# the two kinds: spell and pause give the share of the time on
said = described({k: np.asarray(v) for k, v in kinds["fit"]["best"].items()})
assert np.allclose(said["spell"] / (said["spell"] + said["pause"]), said["on"])
assert np.isclose(schedule["means"]["long"], kinds["fit"]["spell"][0][1])

# one pass over all sources, together and one by one
one_kind = {
    k: jnp.asarray(v)
    for k, v in json.loads((HERE / "fits/on_off.json").read_text())["fits"]["listed"][
        "best"
    ].items()
}
print("ms for all sources together, and one by one", timed(one_kind, looks))

# 20.4: how many are seen again after more than five days, by the day of the second look
table = all_looks().sort_values(["source", "days"])
before = table.groupby("source")[["days", "seen"]].shift()
late = table[(table.days - before.days > 5) & (before.seen == 1)]
print(late.groupby(late.when.dt.date).seen.agg(["mean", "size"]))
