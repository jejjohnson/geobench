"""Two samplers against the exact answer, three ways to get them wrong, and questions that have no formula. Writes `fits/fit.json`."""

import json

import jax
import jax.numpy as jnp
import numpy as np
from made import (
    CONFIG as MADE,
    ENDS,
    HERE,
    STARTS,
    YEARS,
    by_inversion,
    by_thinning,
    clock,
    drawn,
    fitted,
    highest,
    log_rate,
    many,
    monthly,
    real,
)
from pyrox_xtreme.point_processes.primitives import ks_statistic_exp1
from scipy import stats

from geobench.tutorials.runs import rms
from geobench.tutorials.settings import read_settings


CONFIG = read_settings(__file__)


def exact(beta):
    """The storms a year that the rate expects in each month."""
    edges, ahead = clock(beta)
    return np.diff(np.interp(STARTS, edges, ahead))


def smallest_gap(times, mask):
    """The shortest time between two storms of a year, in days. Infinite with fewer than two."""
    gap = np.where(mask[:, 1:], np.diff(times, axis=1), np.inf)
    return gap.min(1) * 365


def in_october(times, mask):
    return (mask & (times >= STARTS[9]) & (times < STARTS[10])).sum(1)


def answers(times, mask):
    """The share of years with two storms close together, and with a busy October."""
    gap = smallest_gap(times, mask)
    return dict(
        close={str(d): float((gap <= d).mean()) for d in CONFIG["close"]},
        curve=[float((gap <= d).mean()) for d in range(1, CONFIG["most"] + 1)],
        busy=float((in_october(times, mask) >= CONFIG["busy"]).mean()),
    )


def range_of(share, years):
    """The usual share among so many years, if each has this chance."""
    law = stats.binom(years, share)
    return [float(law.ppf(q) / years) for q in ENDS[1:]]


def on_the_clock(times, mask, beta):
    """How far the gaps are from the exponential law, on the clock of the season: the years one after the other."""
    edges, ahead = clock(beta)
    year = np.arange(len(times))[:, None]
    total = year * float(ahead[-1]) + np.interp(times, edges, ahead)
    gap = np.diff(total[mask])
    return float(ks_statistic_exp1(jnp.asarray(gap), jnp.ones(len(gap), bool)))


if __name__ == "__main__":
    years, seed = CONFIG["years"], CONFIG["seed"]
    beta = fitted()
    peak = highest(beta)
    top = MADE["spare"] * peak
    truth, whole = exact(beta), float(clock(beta)[1][-1])
    inverted = many(by_inversion, years, seed, beta)
    *thinned, tried = many(by_thinning, years, seed + 1, beta, top)
    off = lambda m: (100 * (monthly(*m) / truth - 1)).tolist()
    *low, _ = many(by_thinning, years, seed + 2, beta, CONFIG["low"])
    coarse = many(
        lambda k, b: by_inversion(k, b, CONFIG["coarse"]), years, seed + 3, beta
    )

    # storms from the posterior: each made year has its own coefficients
    pick = jax.random.randint(jax.random.PRNGKey(seed + 4), (years,), 0, len(drawn()))
    keys = jax.random.split(jax.random.PRNGKey(seed + 5), years)
    betas = drawn()[pick]
    unsure = jax.lax.map(
        lambda a: by_inversion(*a), (keys, betas), batch_size=MADE["batch"]
    )
    unsure = tuple(np.asarray(part) for part in unsure)
    season = answers(*unsure)
    flat = jnp.zeros_like(beta).at[0].set(jnp.log(whole))
    constant = many(by_inversion, years, seed + 6, flat)

    # a ceiling for each month needs the highest rate of each
    fine = np.asarray(
        jnp.exp(
            log_rate(beta)(jnp.linspace(0, 1, CONFIG["pieces"] * CONFIG["fine"] + 1))
        )
    )
    each = fine[:-1].reshape(CONFIG["pieces"], -1).max(1).mean()
    # an instrument that misses a part: what it sees is a thinned record
    clouds, rng = CONFIG["clouds"], np.random.default_rng(seed)
    month = np.searchsorted(STARTS, inverted[0], side="right")
    keep = np.where(np.isin(month, clouds["months"]), clouds["seen"], 1.0)
    seen = inverted[1] & (rng.random(keep.shape) < keep)
    counts = seen.sum(1)
    in_months = np.isin(np.arange(1, 13), clouds["months"])

    share = season["close"][str(CONFIG["question"])]
    out = dict(
        years=years,
        rate=whole,
        top=float(top),
        peak=float(peak),
        exact=truth.tolist(),
        inversion=dict(off=off(inverted), ks=on_the_clock(*inverted, beta)),
        thinning=dict(
            off=off(thinned),
            ks=on_the_clock(*thinned, beta),
            kept=float(thinned[1].sum() / tried.sum()),
        ),
        kept=dict(high=whole / CONFIG["high"], pieces=whole / float(each)),
        low=dict(off=off(low), total=float(100 * (monthly(*low).sum() / whole - 1))),
        coarse=dict(off=off(coarse)),
        made=dict(
            inversion=monthly(*inverted).tolist(),
            thinning=monthly(*thinned).tolist(),
            low=monthly(*low).tolist(),
            coarse=monthly(*coarse).tolist(),
        ),
        questions=dict(
            seasonal=season,
            fixed=answers(*inverted),
            constant=answers(*constant),
            record=answers(*real()),
        ),
        usual={d: range_of(v, YEARS) for d, v in season["close"].items()},
        usual_busy=range_of(season["busy"], YEARS),
        usual_curve=[range_of(v, YEARS) for v in season["curve"]],
        error={
            str(n): float(rms(rng.binomial(n, share, CONFIG["repeats"]) / n - share))
            for n in CONFIG["sizes"]
        },
        clouds=dict(
            mean=float(counts.mean()),
            spread=float(counts.var() / counts.mean()),
            expected=float((truth * np.where(in_months, clouds["seen"], 1.0)).sum()),
        ),
    )
    (HERE / "fits/fit.json").write_text(json.dumps(out, indent=1))
    print(json.dumps({k: v for k, v in out.items() if "curve" not in k}, indent=1))
