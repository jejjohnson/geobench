"""Tutorial 5.4: one model for the rate and the tail, in the numbers of the GEV of a year. Writes `fits/poisson_gev.json`."""

import json
import time

import jax
import jax.numpy as jnp
import numpy as np
import numpyro
import numpyro.distributions as dist
from numpyro.infer import MCMC, NUTS, init_to_value
from peaks import (
    CONFIG as SHARED,
    ENDS,
    HERE,
    YEARS,
    held,
    line_of,
    padded,
    rain,
    storms,
    three,
)
from pyrox_xtreme.primitives import (
    gev_cdf,
    gev_log_prob,
    gev_point_process_log_prob,
    gev_return_level,
    gpd_icdf,
)

from geobench.tutorials.gev import gev_log_prior
from geobench.tutorials.grids import GridPosterior
from geobench.tutorials.runs import effective_draws, run_jobs
from geobench.tutorials.settings import read_settings


CONFIG = read_settings(__file__)
NAMES = ("location", "scale", "shape")


def storms_and_quiet(peaks, there, line, rest, *law, block=CONFIG["day"]):
    """The log-likelihood of the storms above a line, one law, in the numbers of a block of so many days.

    The library adds up the rate over every day. The days without a storm all add the same, so one step that counts for `rest` days stands for them."""
    up = gev_point_process_log_prob(
        peaks, line, *law, steps_per_block=block, mask=there
    )
    return up + gev_point_process_log_prob(
        line, line, *law, steps_per_block=block / rest
    )


@jax.jit
def _points(peaks, there, line, rest, location, scale, shape):
    """The same in every cell."""
    return jax.lax.map(
        lambda c: storms_and_quiet(peaks, there, line, rest, *c),
        (location, scale, shape),
        batch_size=4096,
    )


@jax.jit
def _maxima(values, there, location, scale, shape):
    """The log-likelihood of yearly maxima, in every cell."""

    def one(m, s, x):
        return jnp.where(there, gev_log_prob(values, m, s, x), 0.0).sum()

    return jax.lax.map(lambda c: one(*c), (location, scale, shape), batch_size=4096)


def points(grid, peaks, line, days):
    """The log-likelihood in every cell, from the storms above a line in so many days."""
    law = grid.cells.values()
    return np.asarray(
        _points(*padded(np.asarray(peaks)), line, days - len(peaks), *law)
    )


def maxima(grid, values):
    return np.asarray(_maxima(*padded(np.asarray(values)), *grid.cells.values()))


def new_grid(axes):
    return GridPosterior(axes, gev_log_prior(CONFIG["prior"]), None)


def summary(grid, total, rng=None, size=0):
    """The three numbers, and the storm of 100 years; and draws of them."""
    w = grid.weights(total)
    c = grid.cells
    z = level(SHARED["period"], *c.values())
    out = {k: three(c[k], w) for k in NAMES} | dict(level=three(z, w))
    if rng is None:
        return out
    pick = rng.choice(len(w), size, p=w)
    # anywhere in the cell, or the draws would lie on a lattice
    wide = {k: np.diff(np.unique(c[k]))[0] for k in NAMES}
    return out, {
        k: c[k][pick] + wide[k] * (rng.uniform(size=size) - 0.5) for k in NAMES
    }


def level(period, location, scale, shape):
    """What's passed once in so many years on average: Λ(z) = 1 / T."""
    # the library's period counts years with at least one, 1 / (1 − exp(−1 / T))
    return np.asarray(
        gev_return_level(-1 / np.expm1(-1 / period), location, scale, shape)
    )


def level_period(z, location, scale, shape):
    """Once in how many years a storm passes z: 1 / Λ(z)."""
    return -1 / np.log(np.asarray(gev_cdf(z, location, scale, shape), float))


def cut(law, grow):
    """The same law for the maximum of a block that's `grow` times as long."""
    g = grow ** law["shape"]
    return dict(
        location=law["location"] + law["scale"] * (g - 1) / law["shape"],
        scale=law["scale"] * g,
        shape=law["shape"],
    )


def sampled(peaks, u, size, blocks, seed):
    """NUTS on the numbers of the maximum of a block: what a gradient is worth."""
    asked, prior = CONFIG["chains"], CONFIG["prior"]
    grow = blocks / YEARS  # from a block to a year

    def model():
        free = dist.ImproperUniform(dist.constraints.real, (), ())
        block = dict(
            location=numpyro.sample("location", free),
            scale=numpyro.sample(
                "scale", dist.ImproperUniform(dist.constraints.positive, (), ())
            ),
            shape=numpyro.sample("shape", free),
        )
        # the prior is on the numbers of a year, whatever the blocks are
        law = cut(block, grow)
        numpyro.factor(
            "prior",
            dist.Normal(prior["centre"], prior["reach"]).log_prob(law["location"])
            + dist.HalfNormal(prior["spread"]).log_prob(law["scale"])
            + dist.Normal(0.0, prior["shape"]).log_prob(law["shape"])
            + law["shape"] * jnp.log(grow),  # the Jacobian
        )
        numpyro.factor(
            "storms",
            storms_and_quiet(
                peaks, None, u, size - len(peaks), *block.values(), block=size / blocks
            ),
        )

    kernel = NUTS(
        model,
        target_accept_prob=asked["accept"],
        init_strategy=init_to_value(values=cut(asked["start"], 1 / grow)),
    )
    run = MCMC(
        kernel,
        num_warmup=asked["warmup"],
        num_samples=asked["samples"],
        num_chains=asked["chains"],
        chain_method="vectorized",
        progress_bar=False,
    )
    begin = time.perf_counter()
    run.run(jax.random.PRNGKey(seed), extra_fields=("num_steps", "diverging"))
    chains = run.get_samples(group_by_chain=True)
    taken = int(run.get_extra_fields()["num_steps"].sum())
    z = level(SHARED["period"], *cut(run.get_samples(), grow).values())
    worth = min(sum(effective_draws(np.asarray(c)) for c in chains[k]) for k in NAMES)
    print(blocks, "blocks", round(time.perf_counter() - begin), "s")
    return dict(
        blocks=blocks,
        steps=taken / chains["scale"].size,
        worth=1000 * worth / taken,
        diverging=int(run.get_extra_fields()["diverging"].sum()),
        correlation=float(
            np.corrcoef(run.get_samples()["location"], run.get_samples()["scale"])[0, 1]
        ),
        level=np.quantile(z, ENDS).tolist(),
    )


def made(first):
    """Made-up records of 88 years from a known law, whole and with holes, and how often each way holds the storm of 100 years."""
    asked, grid = CONFIG["made"], new_grid(CONFIG["made_grid"])
    law = tuple(asked[k] for k in NAMES)
    rate = float((1 + law[2] * (asked["from"] - law[0]) / law[1]) ** (-1 / law[2]))
    scale = law[1] + law[2] * (asked["from"] - law[0])
    out = []
    for k in range(first, first + asked["batch"]):
        rng = np.random.default_rng([CONFIG["seed"], 1, k])
        many = rng.poisson(rate, YEARS)
        year = np.repeat(np.arange(YEARS), many)
        z = asked["from"] + np.asarray(
            gpd_icdf(rng.uniform(size=many.sum()), scale, law[2])
        )
        rows = {}
        for name, share in (("whole", 0.0), ("holes", asked["missing"])):
            kept = rng.uniform(size=len(z)) >= share
            top = np.full(YEARS, -np.inf)
            np.maximum.at(top, year[kept], z[kept])
            top = top[np.isfinite(top)]
            up = z[kept & (z > asked["line"])]
            days = YEARS * CONFIG["day"]
            ways = dict(
                maxima=maxima(grid, top),
                points=points(grid, up, asked["line"], days * (1 - share)),
            )
            if share:
                ways["dry"] = points(grid, up, asked["line"], days)
            rows |= {f"{name} {w}": summary(grid, t)["level"] for w, t in ways.items()}
        out.append(rows)
    return dict(first=first, records=out)


def score(records, truth):
    out = {}
    for way in records[0]:
        t = np.array([r[way] for r in records])
        out[way] = held(t, truth) | dict(middle=float(np.median(t[:, 0])))
    return out


if __name__ == "__main__":
    days, rng, grid = (
        rain(),
        np.random.default_rng(CONFIG["seed"]),
        new_grid(CONFIG["grid"]),
    )
    u, year = line_of(days), days.time.dt.year.values
    size = days.size
    peaks, place = storms(days, u)
    top = days.groupby("time.year").max().values
    late, last = (
        year[place] >= CONFIG["half"],
        np.arange(YEARS) >= CONFIG["half"] - SHARED["years"][0],
    )
    size_late = int((year >= CONFIG["half"]).sum())

    # one record, by its maxima, by its storms, and by some of each
    totals = dict(
        maxima=maxima(grid, top),
        points=points(grid, peaks, u, size),
        half=points(grid, peaks[late], u, size_late),
        mixed=points(grid, peaks[late], u, size_late) + maxima(grid, top[~last]),
    )
    periods = np.geomspace(
        CONFIG["periods"][0], CONFIG["periods"][1], CONFIG["periods"][2]
    )
    ways, law = {}, None
    for name, total in totals.items():
        ways[name], kept = summary(grid, total, rng, CONFIG["draws"])
        ways[name]["curve"] = [
            np.quantile(level(t, *kept.values()), ENDS).tolist() for t in periods
        ]
        law = kept if name == "points" else law

    # the same law at other lines, and at one that moves with the season
    moved = []
    for v in CONFIG["lines"]:
        up, _ = storms(days, v)
        row, kept = summary(grid, points(grid, up, v, size), rng, CONFIG["draws"])
        sigma = kept["scale"] + kept["shape"] * (v - kept["location"])
        moved.append(
            row | dict(line=v, many=len(up), sigma=np.quantile(sigma, ENDS).tolist())
        )
    # what one law for the whole year says about the storms of each season
    asked, seasons = CONFIG["season"], []
    busy = np.isin(days.time.dt.month.values, asked["months"])
    for name, part, v in (("busy", busy, asked["high"]), ("calm", ~busy, asked["low"])):
        up, where = storms(days, v)
        above = 1 / level_period(v, *law.values())
        mean = above * part.sum() / CONFIG["day"]
        said = np.quantile(rng.poisson(mean), ENDS).tolist()
        seasons.append(dict(name=name, line=v, seen=int(part[where].sum()), said=said))

    jobs = [(k,) for k in range(0, CONFIG["made"]["records"], CONFIG["made"]["batch"])]
    records = [
        r for d in run_jobs(made, jobs, cores=CONFIG["cores"]) for r in d["records"]
    ]
    truth = float(level(SHARED["period"], *(CONFIG["made"][k] for k in NAMES)))

    out = dict(
        line=u,
        place=place.tolist(),
        maxima=top.tolist(),
        periods=periods.tolist(),
        ways=ways,
        kept={k: v[: CONFIG["kept"]].tolist() for k, v in law.items()},
        moved=moved,
        seasons=seasons,
        half=CONFIG["half"],
        correlation=[
            dict(
                blocks=b,
                value=float(np.corrcoef(*list(cut(law, YEARS / b).values())[:2])[0, 1]),
            )
            for b in CONFIG["blocks"]
        ],
        chains=[
            sampled(jnp.asarray(peaks), u, size, b, CONFIG["seed"])
            for b in CONFIG["chains"]["blocks"]
        ],
        made=dict(truth=truth, ways=score(records, truth)),
    )
    (HERE / "fits/poisson_gev.json").write_text(json.dumps(out, indent=1))
    for name, row in ways.items():
        print(name, {k: np.round(row[k], 2).tolist() for k in (*NAMES, "level")})
    for row in moved:
        print(
            row["line"],
            row["many"],
            {k: np.round(row[k], 2).tolist() for k in (*NAMES, "sigma", "level")},
        )
    print(*seasons, sep="\n")
    print(out["correlation"], *out["chains"], sep="\n")
    print(truth, json.dumps(out["made"]["ways"], indent=1))
