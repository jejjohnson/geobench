"""The rate of storms through the year: three models, their scores on years they haven't seen, chances for a window, and the clock of the season. Writes `fits/fit.json` and `fits/draws.npz`."""

import json

import jax
import jax.numpy as jnp
import numpy as np
from numpyro.infer import MCMC, NUTS
from pyrox_xtreme.point_processes.primitives import ks_statistic_exp1
from scipy import stats
from season import CONFIG as KEPT
from season import (
    ENDS,
    GRID,
    HERE,
    LENGTHS,
    ahead_of,
    by_month,
    heavy_days,
    month_law,
    YEARS,
    fit_waves,
    in_window,
    log_joint,
    phase_of,
    share_of_months,
    storms,
    waves,
)

from geobench.tutorials.settings import read_settings


CONFIG = read_settings(__file__)


def sampled(phase, years, many):
    """Draws of the coefficients by NUTS."""

    mask = jnp.ones(len(phase), bool)
    start, _ = fit_waves(phase, mask, float(years), many)
    run = MCMC(
        NUTS(potential_fn=lambda b: -log_joint(b, phase, mask, years)),
        num_warmup=CONFIG["warmup"],
        num_samples=CONFIG["draws"],
        num_chains=CONFIG["chains"],
        chain_method="vectorized",
        progress_bar=False,
    )
    key = jax.random.PRNGKey(CONFIG["seed"])
    run.run(key, init_params=jnp.tile(start, (CONFIG["chains"], 1)))
    return np.asarray(run.get_samples())


def scores(table):
    """The log-probability of years that were left out, beside that of a constant rate."""
    first = KEPT["years"][0]
    fold = (table.year.to_numpy() - first) * CONFIG["folds"] // YEARS
    each = np.bincount((np.arange(YEARS)) * CONFIG["folds"] // YEARS)
    names = [*(f"waves {k}" for k in CONFIG["tried"]), "months"]
    out = {name: np.zeros(CONFIG["folds"]) for name in names}
    phase = jnp.asarray(table.phase.to_numpy())
    for i in range(CONFIG["folds"]):
        seen, hidden = (
            table.phase[fold != i].to_numpy(),
            table.phase[fold == i].to_numpy(),
        )
        years = YEARS - each[i]
        for k in CONFIG["tried"]:
            beta, _ = fit_waves(phase, jnp.asarray(fold != i), float(years), k)
            total = each[i] * np.exp(waves(GRID, k) @ beta).mean()
            out[f"waves {k}"][i] = float((waves(hidden, k) @ beta).sum() - total)
        rate = month_law(by_month(seen), years).mean()
        out["months"][i] = float(
            (np.log(rate) * by_month(hidden)).sum() - each[i] * (rate * LENGTHS).sum()
        )
    base = out["waves 0"]
    return {
        k: dict(gain=float((v - base).sum()), better=int((v > base).sum()))
        for k, v in out.items()
    }


def spread(year, month):
    """The variance over the mean of the counts, month by month."""
    counts = np.zeros((YEARS, 12))
    np.add.at(counts, (np.asarray(year) - KEPT["years"][0], np.asarray(month) - 1), 1)
    expected = counts.mean(0)
    return float((((counts - expected) ** 2) / expected).sum() / (YEARS * 12 - 12))


def three(values):
    return np.quantile(values, ENDS).tolist()


def chances(draws, table, years=YEARS):
    """The chance of at least one storm in a window, from the waves, the months and a constant rate, and how many years had one."""
    many = (draws.shape[1] - 1) // 2
    rng = np.random.default_rng(CONFIG["seed"])
    months = month_law(by_month(table.phase), years).rvs(
        (len(draws), 12), random_state=rng
    )
    constant = len(table) / years
    out = {}
    for name, (date, days) in CONFIG["windows"].items():
        start = phase_of(date)
        rate = np.exp(draws @ np.asarray(waves(in_window(start, days), many)).T)
        inside = (table.phase - start) % 1 < days / 365
        out[name] = dict(
            expected=three(rate.sum(1) / 365),
            waves=three(-np.expm1(-rate.sum(1) / 365)),
            months=three(-np.expm1(-months @ share_of_months(start, days))),
            constant=float(-np.expm1(-constant * days / 365)),
            seen=[int(table.year[inside].nunique()), years],
        )
    return out


def usual_distances(beta):
    """How far the gaps of a record that does come from the smooth rate are from the exponential law, on the clock that is fitted to that record."""
    rng, ahead = np.random.default_rng(CONFIG["seed"]), ahead_of(beta)
    ends = np.linspace(0, 1, len(ahead))
    size = int(3 * YEARS * ahead[-1])  # the padded length of a record

    @jax.jit
    def distance(time, mask, phase):
        fitted, _ = fit_waves(phase, mask, float(YEARS), KEPT["waves"])
        steps = jnp.exp(waves(GRID, KEPT["waves"]) @ fitted) / len(GRID)
        own = jnp.concatenate([jnp.zeros(1), jnp.cumsum(steps)])
        on_clock = time * own[-1] + jnp.interp(phase, ends, own)
        return ks_statistic_exp1(jnp.diff(on_clock), mask[1:])

    out = []
    for _ in range(CONFIG["simulated"]):
        n = rng.poisson(YEARS * ahead[-1])
        total = np.sort(rng.uniform(0, YEARS * ahead[-1], n))
        time, within = np.divmod(total, ahead[-1])
        pad = (0, size - n)
        phase = np.pad(np.interp(within, ahead, ends), pad)
        out.append(distance(np.pad(time, pad), np.arange(size) < n, phase))
    return np.array(out)


def clock(table, beta):
    """Gaps between storms by the calendar and on the clock of the season, in expected storms, against the exponential law."""
    ahead = ahead_of(beta)
    ends = np.linspace(0, 1, len(ahead))
    year = table.year.to_numpy() - KEPT["years"][0]
    t = {
        "calendar": (year + table.phase.to_numpy()) * len(table) / YEARS,
        "season": year * ahead[-1] + np.interp(table.phase, ends, ahead),
    }
    out = {}
    for name, time in t.items():
        gap = np.diff(time)
        out[name] = dict(
            values=gap.tolist(),
            ks=float(ks_statistic_exp1(jnp.asarray(gap), jnp.ones(len(gap), bool))),
        )
    usual = usual_distances(beta)
    out["usual"] = three(usual)
    out["p"] = {k: float((usual >= out[k]["ks"]).mean()) for k in t}
    return out


def peak(draws, many):
    """The date of the highest rate, as a day of the year, and how much higher it is than the lowest."""
    rate = np.exp(draws @ np.asarray(waves(GRID, many)).T)
    return dict(
        day=three(np.floor(GRID[rate.argmax(1)] * 365) + 1),
        ratio=three(rate.max(1) / rate.min(1)),
        highest=three(rate.max(1)),
        lowest=three(rate.min(1)),
    )


if __name__ == "__main__":
    table, many = storms(), KEPT["waves"]
    phase = jnp.asarray(table.phase.to_numpy())
    draws = sampled(phase, YEARS, many)
    beta, cov = fit_waves(phase, jnp.ones(len(phase), bool), float(YEARS), many)
    counts = (
        table.groupby("year")
        .size()
        .reindex(range(KEPT["years"][0], KEPT["years"][1] + 1), fill_value=0)
    )
    n, heavy = by_month(table.phase), heavy_days().index
    late = table.year.to_numpy() >= CONFIG["halves"]
    before = CONFIG["halves"] - KEPT["years"][0]
    parts = [(~late, before), (late, YEARS - before)]  # which storms, how many years
    halves = [
        sampled(jnp.asarray(table.phase[p].to_numpy()), many_years, many)
        for p, many_years in parts
    ]
    law = month_law(n, YEARS)
    out = dict(
        storms=len(table),
        years=YEARS,
        dispersion=float(counts.var() / counts.mean()),
        within_months=spread(table.year, table.day.dt.month),
        # the same when every heavy day counts, also those of one storm
        heavy_days=dict(days=len(heavy), within_months=spread(heavy.year, heavy.month)),
        none=int((counts == 0).sum()),
        beta=np.asarray(beta).tolist(),
        sd=np.sqrt(np.diag(cov)).tolist(),
        nuts=dict(mean=draws.mean(0).tolist(), sd=draws.std(0).tolist()),
        months=dict(counts=n.tolist(), rate=[law.ppf(q).tolist() for q in ENDS]),
        scores=scores(table),
        most_likely=[
            np.asarray(
                fit_waves(phase, jnp.ones(len(phase), bool), float(YEARS), k)[0]
            ).tolist()
            for k in CONFIG["tried"]
        ],
        chances=chances(draws, table),
        clock=clock(table, np.asarray(beta)),
        peak=peak(draws, many),
        # how often two halves with the same rate differ at least as much
        halves_p=float(
            stats.binomtest(int(late.sum()), len(table), 1 - before / YEARS).pvalue
        ),
        halves=[
            dict(
                storms=int(p.sum()),
                peak=peak(d, many),
                chances=chances(d, table[p], many_years),
            )
            for (p, many_years), d in zip(parts, halves, strict=True)
        ],
    )
    (HERE / "fits/fit.json").write_text(json.dumps(out, indent=1))
    np.savez_compressed(
        HERE / "fits/draws.npz", all=draws, first=halves[0], second=halves[1]
    )
