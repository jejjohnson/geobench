"""Tutorial 27.3: a site with a hidden switch. How long it stays on, how soon a look is a
new look, and what twenty looks say if we forget that."""

import jax
import numpy as np
from plumax.population import PersistencePrior, fit_persistence
from scipy.optimize import minimize
from scipy.stats import beta
from site_record import DAY, TAILS, load, save

from geobench.tutorials.settings import read_settings


jax.config.update("jax_enable_x64", True)
CONFIG = read_settings(__file__)
HOUR = DAY // 24


def spells(on):
    """The lengths of the whole stretches of on and off, in hours."""
    edges = np.flatnonzero(np.diff(on.astype(int))) + 1
    length, state = np.diff(edges) / HOUR, on[edges[:-1]]
    return length[state], length[~state]


def pairs(on, steps):
    """How often the site is on at two moments so far apart, and on at the first one."""
    both = [(on[: len(on) - d] & on[d:]).mean() for d in steps]
    first = [on[: len(on) - d].mean() for d in steps]
    return np.array(both), np.array(first)


def the_switch(on, rng):
    """The record's own clock: what one look says about the next, and the switch that
    follows it best."""
    hours = np.array(CONFIG["lags"])
    steps = np.round(hours * HOUR).astype(int)
    both, first = pairs(on, steps)
    again, share = both / first, on.mean()
    size = int(CONFIG["blocks"] * DAY)
    pieces = np.array(
        [
            # both counts of each lag, from the first looks of one piece
            [
                [(on[i : i + size] & on[i + d : i + d + size]).mean() for d in steps],
                [on[i : i + size].mean()] * len(steps),
            ]
            for i in range(0, len(on) - size - steps[-1], size)
        ]
    )
    drawn = pieces[rng.integers(len(pieces), size=(CONFIG["draws"], len(pieces)))].sum(
        1
    )
    # P(on again) = share + (1 − share) exp(−pace · gap)
    model = lambda pace: share + (1 - share) * np.exp(-pace * hours)
    pace = np.exp(
        minimize(
            lambda p: ((again - model(np.exp(p[0]))) ** 2).sum(),
            [np.log(CONFIG["begin"])],
            method="Nelder-Mead",
        ).x[0]
    )
    long_on, long_off = spells(on)
    about = lambda v: dict(
        count=len(v),
        mean=v.mean(),
        middle=np.median(v),
        ends=np.quantile(v, TAILS),
        longest=v.max(),
    )
    return dict(
        share=share,
        hours=hours,
        again=again,
        ends=np.quantile(drawn[:, 0] / drawn[:, 1], TAILS, axis=0),
        pace=pace,  # per hour: of switching on and off together
        forgets=1 / pace,
        switch=dict(on=share * pace, off=(1 - share) * pace),
        model=model(pace),
        on=about(long_on),
        off=about(long_off),
    )


def worth(pace):
    """How many looks that don't know of each other `looks` looks are worth, by the hours
    between them."""
    n, gaps = CONFIG["effective"]["looks"], np.array(CONFIG["effective"]["gaps"])
    k = np.arange(1, n)
    alike = np.exp(-pace * gaps[:, None] * k)
    return dict(looks=n, gaps=gaps, worth=n / (1 + 2 * ((1 - k / n) * alike).sum(1)))


def plan_minutes(days, a_day, apart):
    """The minutes of a plan's looks, from the look that found the site."""
    day = CONFIG["day"] * HOUR * np.arange(1, days + 1)
    return np.round(day[:, None] + apart * HOUR * np.arange(a_day)).astype(int).ravel()


def records(on, rng):
    """Each plan many times over the real record, from a moment in which the site was on:
    the share from counting, and from a model with a switch."""
    c, out, share = CONFIG["fit"], {}, on.mean()
    prior = PersistencePrior(c["begins"], c["wide"], c["stops"], c["wide"])
    for i, (name, plan) in enumerate(CONFIG["plans"].items()):
        at = plan_minutes(*plan)
        found = rng.choice(np.flatnonzero(on[: len(on) - at[-1]]), CONFIG["records"])
        seen = on[found[:, None] + at]
        k, n = seen.sum(1), seen.shape[1]
        low, high = (beta.ppf(t, k + 0.5, n - k + 0.5) for t in TAILS)
        low, high = np.where(k == 0, 0, low), np.where(k == n, 1, high)
        # the look that found it, and then the plan
        seen = np.c_[np.ones(len(seen), bool), seen]
        times = np.tile(np.r_[0, at] / DAY, (len(seen), 1))
        good = c["sure"]
        chance = np.stack(
            [np.where(seen, 1 - good, good), np.where(seen, good, 1 - good)], -1
        )
        fit = fit_persistence(
            times,
            chance,
            np.ones_like(seen),
            seen,
            np.zeros(len(seen), int),
            levels_kg_h=np.ones(1),
            prior=prior,
            num_warmup=c["warmup"],
            num_samples=c["samples"],
            key=jax.random.fold_in(jax.random.key(CONFIG["seed"]), i),
        )
        inside = lambda a, b: ((a <= share) & (share <= b)).mean()
        out[name] = dict(
            plan=plan,
            counted=dict(
                middle=k / n,
                width=(high - low).mean(),
                holds=inside(low, high),
                scatter=(k / n).std(),
                mean=(k / n).mean(),
            ),
            switch=dict(
                middle=fit.pi_on,
                width=float((fit.pi_on_hi - fit.pi_on_lo).mean()),
                holds=float(inside(fit.pi_on_lo, fit.pi_on_hi)),
                mean=float(fit.pi_on.mean()),
            ),
            shown=dict(
                at=at / HOUR,
                seen=seen[:6, 1:].astype(int),
                found=found[:6],
                counted=np.c_[low, high][:6],
                switch=np.c_[fit.pi_on_lo, fit.pi_on_hi][:6],
            ),
        )
    return out


if __name__ == "__main__":
    rng = np.random.default_rng(CONFIG["seed"])
    on = load()["on"]
    switch = the_switch(on, rng)
    save(
        "switch",
        dict(switch=switch, worth=worth(switch["pace"]), plans=records(on, rng)),
    )
