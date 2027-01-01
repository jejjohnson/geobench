"""The numbers of 20.4: how many leaks a picture holds, when we know where they can be."""

import itertools

import jax
import jax.numpy as jnp
import numpy as np
from balance import MADE, Ground, Plumes, leaks, line
from fit_cut import pair
from inversion import (
    CONFIG as USUAL,
    HERE,
    HOUR,
    SIZE,
    cells,
    chain,
    reader_of,
    real,
    save,
    shared_out,
    solve,
)
from winds import learned

from geobench.tutorials.runs import run_jobs
from geobench.tutorials.settings import read_settings


CONFIG = read_settings(__file__)
SITES = jnp.array(CONFIG["sites"])
COUNT = len(SITES)
SHARED = jnp.array([1, 4, 5])  # the turn, the width and its growth: one wind for all
# each way to set the switches: 1 is a site that leaks. We know that the first one does
SWITCHES = jnp.array([(1, *s) for s in itertools.product([0, 1], repeat=COUNT - 1)])
WIND = MADE["shown"]["station"]["wind"]


def rates(z):
    """Q / U of each site [kg/m]."""
    middle, wide = USUAL["rate"]
    return middle * jnp.exp(wide * z[len(SHARED) :])


def predict(reader, z, on):
    """The picture of all the sites whose switch is on."""
    t = real(jnp.zeros(SIZE).at[SHARED].set(z[: len(SHARED)]))
    one = lambda site: chain(t.at[0].set(0.0).at[2:4].set(site))
    return reader(jnp.einsum("s,src->rc", on * rates(z), jax.vmap(one)(SITES)))


@jax.jit
def fit(reader, picture, on):
    """The best wind and rates for some switches, their covariance, and the logarithm of
    the evidence: how likely the picture is when everything else is averaged over."""
    start = jnp.zeros(len(SHARED) + COUNT)
    z, own, bars, cost = solve(reader, picture, lambda z: predict(reader, z, on), start)
    return z, own, bars, 0.5 * jnp.linalg.slogdet(bars)[1] - cost


@jax.jit
def every(reader, picture):
    """The fit for each way to set the switches, one after the other."""
    return jax.lax.map(lambda on: fit(reader, picture, on), SWITCHES)


def pictures(shape=None):
    """The ground, its reader and the plumes of 1 kg/h in the weather of the station."""
    ground = Ground()
    with np.load(HERE / "fits/field.npz") as f:
        gas = f["gas"] / (1000 * ground.unit)
    return ground, reader_of(ground, shape), gas


def picture_of(ground, gas, ratio, number):
    """A reading of a leak at A and one at B, `ratio` times as large."""
    rng = np.random.default_rng([CONFIG["seed"], number])
    a, b = gas[number], gas[number + len(gas) // 2]
    both = CONFIG["rate"] * pair(a, ratio * b)
    return ground.read(both) + ground.piece(rng, both.shape)


def part(ratio, first, shape=None):
    """Every second picture of one ratio: the evidence of each way to set the switches,
    and what the fits say."""
    ground, reader, gas = pictures(shape)
    out = {k: [] for k in ("evidence", "line", "z", "own", "bars")}
    for n in range(first, CONFIG["pairs"], 2):
        picture = jnp.array(cells(picture_of(ground, gas, ratio, n)))
        z, own, bars, evidence = every(reader, picture)
        values = evidence, SWITCHES * jax.vmap(rates)(z), z, own, bars
        for k, v in zip(out, values, strict=True):
            out[k].append(np.array(v))
    name = f"{'learn' if first == 0 else 'test'}_{CONFIG['ratios'].index(ratio)}"
    return dict(name=name, of={k: np.array(v) for k, v in out.items()})


def clumps(singles):
    """How the leftovers of some pictures with one leak are shared out over the waves."""
    ground, reader, gas = pictures()
    left = []
    for i, n in enumerate(range(0, CONFIG["pairs"], 2)):
        picture = cells(picture_of(ground, gas, 0.0, n))
        left.append(
            picture - predict(reader, jnp.array(singles["z"][i, 0]), SWITCHES[0])
        )
    return shared_out(np.array(left), reader.ground)


def belief(evidence):
    """The chance of each way to set the switches, after the picture."""
    on = np.asarray(SWITCHES).sum(1) - 1
    chance = np.log(CONFIG["chance"] / (1 - CONFIG["chance"])) * on + evidence
    chance = np.exp(chance - chance.max(-1, keepdims=True))
    return chance / chance.sum(-1, keepdims=True)


def more(evidence, site):
    """ln of how much likelier the picture is when a site leaks than when it doesn't,
    for the best setting of the other switches."""
    on = np.asarray(SWITCHES)[:, site] == 1
    return evidence[..., on].max(-1) - evidence[..., ~on].max(-1)


def count(found, k):
    """What one error model makes of the pictures it wasn't made from. The line that a
    second leak has to pass comes from the other half of the pictures with one leak."""
    extra = lambda e: e[:, 1:].max(1) - e[:, 0]  # over the first leak alone
    limit = float(
        np.quantile(extra(found["learn_0"]["evidence"]), 1 - CONFIG["wrongly"])
    )
    ends = lambda v: np.quantile(v, [0.1, 0.5, 0.9]).tolist()
    out = []
    for i, ratio in enumerate(CONFIG["ratios"]):
        one = found[f"test_{i}"]
        evidence, on = one["evidence"], np.asarray(SWITCHES)
        chance = belief(evidence)
        likely = on[chance.argmax(1)]
        # the best fit in which B leaks
        b = np.where(on[:, 1] == 1, evidence, -np.inf).argmax(1)
        each = np.arange(len(b))
        size = one["line"][each, b] * line(k, WIND) * HOUR / CONFIG["rate"]
        bars = one["bars"][each, b][:, len(SHARED) :, len(SHARED) :]
        out.append(
            dict(
                ratio=ratio,
                second=float((likely[:, 1:].sum(1) > 0).mean()),
                leaks=[float((likely.sum(1) == n).mean()) for n in range(1, COUNT + 1)],
                found=float(likely[:, 1].mean()),
                right=float((likely == [1, ratio > 0, 0, 0]).all(1).mean()),
                over=float((extra(evidence) > limit).mean()),
                found_over=float((more(evidence, 1) > limit).mean()),
                gains=more(evidence, 1).tolist(),
                extra=extra(evidence).tolist(),
                first=ends(size[:, 0]),
                size=ends(size[:, 1]),
                sizes=size[:, 1].tolist(),
                firsts=size[:, 0].tolist(),
                bound=float(
                    np.median(bars[:, 0, 1] / np.sqrt(bars[:, 0, 0] * bars[:, 1, 1]))
                ),
            )
        )
    return dict(limit=limit, of=out)


def shown(one, kinds, k):
    """A picture of the page, the picture that each setting of the switches predicts, and
    the chance of each setting for each error model."""
    ground, reader, gas = pictures()
    picture = jnp.array(cells(picture_of(ground, gas, one["ratio"], one["number"])))
    out = dict(ratio=one["ratio"], reading=np.array(picture).tolist(), of={})
    for name, shape in kinds.items():
        z, own, _, evidence = every(reader_of(ground, shape), picture)
        size = SWITCHES * jax.vmap(rates)(z) * line(k, WIND) * HOUR
        out["of"][name] = dict(
            gain=np.array(evidence - evidence[0]).tolist(),
            chance=belief(np.array(evidence)).tolist(),
            sizes=np.array(size).tolist(),
            own=np.array(own).tolist(),
        )
        if name == "white":
            made = jax.vmap(predict, (None, 0, 0))(reader, z, SWITCHES)
            out["made"] = np.array(made).tolist()
    return out


if __name__ == "__main__":
    jobs = [(r, first) for r in CONFIG["ratios"] for first in (0, 1)]
    tell = lambda made: {m["name"]: m["of"] for m in made}
    white = tell(run_jobs(part, jobs))
    shape = clumps(white["learn_0"])
    clumpy = tell(run_jobs(part, [(*j, shape) for j in jobs]))
    world = Plumes(Ground().unit)
    k, own = learned(world.wind, leaks())
    save(
        "two",
        dict(
            names=CONFIG["names"],
            sites=CONFIG["sites"],
            switches=np.array(SWITCHES).tolist(),
            chance=CONFIG["chance"],
            rate=CONFIG["rate"],
            wrongly=CONFIG["wrongly"],
            wind=WIND,
            size=MADE["size"] * USUAL["bin"],
            source=[s / USUAL["bin"] for s in MADE["source"]],
            shown=[
                shown(one, dict(white=None, clumps=shape), k) for one in CONFIG["shown"]
            ],
            white=count(white, k),
            clumps=count(clumpy, k),
        ),
    )
