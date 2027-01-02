"""Tutorial 27.4: does one leak set off the next? A Hawkes process at five machines, with
the wind that cuts one leak in two."""

import numpy as np
from fit_memory import fitted as fitted_pauses, pauses
from scipy.signal import lfilter
from scipy.stats import chi2
from site_record import (
    CONFIG as RECORD,
    TAILS,
    by_machine,
    covered,
    leaks_of,
    load,
    quiet,
    save,
)

from geobench.tutorials.runs import run_jobs
from geobench.tutorials.settings import read_settings


CONFIG = read_settings(__file__)
STEP = CONFIG["step"]
HOURS = STEP / 60  # of a cell
logs = lambda a, b, n: np.geomspace(a, b, int(n))
FADES, EFFECTS = logs(*CONFIG["fades"]), logs(*CONFIG["effects"])


def cells(leaks, minutes):
    """For each machine and cell of ten minutes: the leaks that begin, the leaks that have
    just ended, and the hours in which a new leak would have been noticed."""
    count = minutes // STEP
    begun, ended, open_ = (np.zeros((len(leaks), count)) for _ in range(3))
    open_[:] = quiet(leaks, minutes)[: count * STEP].reshape(count, STEP).sum(1) / 60
    for k, its in enumerate(leaks):
        for where, at in ((begun, its[:, 0]), (ended, its[:, 1] + 1)):
            at = at[at < count * STEP] // STEP
            np.add.at(where[k], at, 1)
    return begun, ended, open_


def echo(ended, fade, others=False):
    """What the leaks before add to the rate of each cell, per hour, if each sets off one
    leak. With `others`, those of the other machines, shared out among them."""
    keep = np.exp(-HOURS / fade)
    own = lfilter([1 - keep], [1, -keep], ended, axis=1) / HOURS
    own = np.c_[np.zeros(len(own)), own[:, :-1]]  # from the next cell on
    return (own.sum(0) - own) / (len(own) - 1) if others else own


def best(begun, open_, echoes, fixed=None):
    """The best rate of each machine, and how many leaks each leak sets off for every
    echo, by expectation and maximisation. `fixed` holds the effects."""
    k, t = np.nonzero(begun)
    w, hours = begun[k, t], open_.sum(1)
    at = np.array([e[k, t] for e in echoes]).reshape(len(echoes), len(k))
    weight = np.array([(e * open_).sum() for e in echoes])
    base = np.bincount(k, w, len(begun)) / hours
    size = (
        np.full(len(echoes), CONFIG["begin"])
        if fixed is None
        else np.asarray(fixed, float)
    )
    for _ in range(CONFIG["rounds"]["free" if fixed is None else "fixed"]):
        rate = base[k] + size @ at
        new = np.bincount(k, w * base[k] / rate, len(begun)) / hours
        if fixed is None:
            size = size * (at * (w / rate)).sum(1) / weight
        base = new
    return base, size


def log_chance(begun, open_, echoes, base, size, cells=slice(None)):
    rate = np.tile(base[:, None], begun.shape[1])
    for s, e in zip(size, echoes, strict=True):
        rate = rate + s * e
    rate, b, o = rate[:, cells], begun[:, cells], open_[:, cells]
    return (b[b > 0] * np.log(rate[b > 0])).sum() - (rate * o).sum()


def fitted(begun, ended, open_):
    """The best fit over all fades, for a leak that acts on its own machine."""
    flat = log_chance(begun, open_, [], *best(begun, open_, []))
    tops = []
    for fade in FADES:
        e = [echo(ended, fade)]
        base, size = best(begun, open_, e)
        tops.append((log_chance(begun, open_, e, base, size), fade, size[0], base))
    top, fade, effect, base = max(tops, key=lambda x: x[0])
    return dict(gain=top - flat, fade=fade, effect=effect, rates=base * 24)


def ranges(begun, ended, open_):
    """The ranges of the fade and the effect, from the chance of each pair of them with
    the best rates for it."""
    grid = np.empty((len(FADES), len(EFFECTS)))
    for i, fade in enumerate(FADES):
        e = [echo(ended, fade)]
        for j, effect in enumerate(EFFECTS):
            base, size = best(begun, open_, e, [effect])
            grid[i, j] = log_chance(begun, open_, e, base, size)
    law = np.exp(grid - grid.max())
    law /= law.sum()
    ends = lambda p, v: v[np.searchsorted(p.cumsum(), TAILS)]
    return dict(
        effect_ends=ends(law.sum(0), EFFECTS), fade_ends=ends(law.sum(1), FADES)
    )


def others(begun, ended, open_, fade):
    """The same with leaks that also act on the other machines."""
    e = [echo(ended, fade), echo(ended, fade, others=True)]
    base, size = best(begun, open_, e)
    alone = best(begun, open_, e[:1])
    return dict(
        own=size[0],
        others=size[1],
        gain=log_chance(begun, open_, e, base, size)
        - log_chance(begun, open_, e[:1], *alone),
    )


def hidden(begun, ended, open_):
    """The gain over constant rates on each tenth of the record, by fits that did not see
    when its leaks began."""
    n = begun.shape[1]
    block = np.arange(n) * CONFIG["blocks"] // n
    echoes = [echo(ended, f) for f in FADES]
    gains = []
    for b in range(CONFIG["blocks"]):
        rest = open_ * (block != b)
        seen = begun * (block != b)
        fits = [(best(seen, rest, [e]), e) for e in echoes]
        (base, size), e = max(fits, key=lambda f: log_chance(seen, rest, [f[1]], *f[0]))
        flat = best(seen, rest, [])
        here = block == b
        gains.append(
            log_chance(begun, open_, [e], base, size, here)
            - log_chance(begun, open_, [], *flat, here)
        )
    return gains


def alone(*c):
    """The fit for some of the machines, without their rates, and its gain on hidden days."""
    fit = fitted(*c)
    return {k: fit[k] for k in ("gain", "fade", "effect")} | dict(
        hidden=sum(hidden(*c))
    )


def after(begun, ended, open_):
    """The rate at a machine by the hours since its own last leak ended, over its mean."""
    edges = np.r_[0, CONFIG["after"]]
    hits, hours, usual = np.zeros((3, len(edges) - 1))
    mean = begun.sum(1) / open_.sum(1)
    for k in range(len(begun)):
        last = np.full(begun.shape[1], -1)
        at = np.flatnonzero(ended[k])
        last[at] = at
        last = np.maximum.accumulate(last)
        age = np.where(last >= 0, (np.arange(len(last)) - last) * HOURS, np.inf)
        age = np.r_[np.inf, age[:-1]]
        for j, (a, b) in enumerate(zip(edges[:-1], edges[1:], strict=True)):
            m = (age >= a) & (age < b)
            hits[j] += begun[k, m].sum()
            hours[j] += open_[k, m].sum()
            usual[j] += open_[k, m].sum() * mean[k]
    low = chi2.ppf(TAILS[0], 2 * np.maximum(hits, 1e-9)) / 2
    high = chi2.ppf(TAILS[1], 2 * hits + 2) / 2
    return dict(
        edges=edges,
        leaks=hits,
        usual=usual,
        times=hits / usual,
        ends=[low / usual, high / usual],
    )


def made_site(rates, effect, sees, rng):
    """Leaks that begin at any time, as often as `rates` say (a day), each of which sets
    off `effect` more on average, and what the sensors make of them when the wind lets
    them see. Like the real ones they see one leak at a time, and say whose it is."""
    minutes = sees.shape[1]
    spell = CONFIG["made"]["spell"] * 60
    seen = np.zeros(sees.shape, bool)
    for k, rate in enumerate(rates):
        begin = rng.integers(minutes, size=rng.poisson(rate * minutes / 1440))
        begins, ends = [], []
        while len(begin):
            end = begin + rng.exponential(spell, len(begin)).astype(int)
            begins, ends = np.r_[begins, begin], np.r_[ends, end]
            # the ones that they set off
            parent = np.repeat(end, rng.poisson(effect, len(end)))
            begin = parent + rng.exponential(
                CONFIG["made"]["fade"] * 60, len(parent)
            ).astype(int)
            begin = begin[begin < minutes]
        if len(begins):
            seen[k] = (
                covered(
                    minutes,
                    np.asarray(begins, int),
                    np.minimum(ends, minutes - 1).astype(int),
                )
                & sees[k]
            )
    spike = np.flatnonzero(seen.any(0))
    cut = np.flatnonzero(np.diff(spike) > RECORD["rest"]) + 1
    first, last = spike[np.r_[0, cut]], spike[np.r_[cut - 1, len(spike) - 1]]
    whose = seen[:, first].argmax(0)
    return [np.c_[first, last][whose == k] for k in range(len(rates))]


def one_made(rng, effect, rates, sees):
    """Both fits for one made site. With an after-effect fewer leaks begin by themselves."""
    found = made_site(rates * (1 - effect), effect, sees, rng)
    out = dict(effect=effect)
    for name, join in (("counted", False), ("joined", True)):
        leaks = [leaks_of(*x.T, s, join) for x, s in zip(found, sees, strict=True)]
        fit = fitted(*cells(leaks, sees.shape[1]))
        shapes = [
            fitted_pauses(*pauses(x, leaks, sees.shape[1])[:2])[0]
            if len(x) >= CONFIG["made"]["fewest"]
            else None
            for x in leaks
        ]
        out[name] = dict(
            leaks=sum(map(len, leaks)),
            shapes=shapes,
            **{k: fit[k] for k in ("gain", "effect", "fade")},
        )
    return out


if __name__ == "__main__":
    rng = np.random.default_rng(CONFIG["seed"])
    site = load()
    sees = site["sees"]
    real = {}
    for name, join in (("counted", False), ("joined", True)):
        leaks = by_machine(site, join)
        c = cells(leaks, sees.shape[1])
        fit = fitted(*c)
        gains = hidden(*c)
        real[name] = dict(
            leaks=sum(map(len, leaks)),
            each=[len(x) for x in leaks],
            open=c[2].sum(1),
            **fit,
            **ranges(*c),
            others=others(*c, fit["fade"]),
            hidden=sum(gains),
            blocks=gains,
            after=after(*c),
            # the same without the busiest machine, the last one
            rest=alone(*(x[:-1] for x in c)),
            busiest=alone(*(x[-1:] for x in c)),
        )
    # the same wind over sites without any after-effect, as busy as ours
    rates = (
        CONFIG["made"]["busier"]
        * np.array(real["joined"]["each"])
        / (sees.shape[1] / 1440)
    )
    effects = np.repeat(CONFIG["made"]["effects"], CONFIG["made"]["sites"])
    streams = rng.spawn(len(effects))
    made = run_jobs(
        one_made, [(r, e, rates, sees) for r, e in zip(streams, effects, strict=True)]
    )
    save(
        "after", dict(machines=[str(s) for s in site["sources"]], real=real, made=made)
    )
