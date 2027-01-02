"""Tutorial 27.5: a rate that drifts for reasons nobody knows. A log-Gaussian Cox process
at the machines of the gas site, alone and next to the after-effect of 27.4."""

from concurrent.futures import ProcessPoolExecutor
from functools import partial

import numpy as np
from fit_after import STEP as FINE, best, cells, echo, log_chance
from fit_memory import fitted as weibull
from scipy.stats import norm
from site_record import DAY, TAILS, by_machine, ends, law_of, load, save

from geobench.tutorials.settings import read_settings


CONFIG = read_settings(__file__)
HOURS = CONFIG["step"] / 60
PER = CONFIG["step"] // FINE  # cells of 27.4 in one of ours
REACH = CONFIG["states"]["reach"]
STATES = np.linspace(-REACH, REACH, CONFIG["states"]["points"])
START = norm.pdf(STATES) / norm.pdf(STATES).sum()
logs = lambda low, high, many: np.geomspace(low, high, many)
LASTS, SPREADS = logs(*CONFIG["lasts"]), logs(*CONFIG["spreads"])
MODELS = ("flat", "after", "drift", "both")


def steps(last):
    """The chance to go from each state to each other one in a cell, for a curve that
    remembers `last` days. The grid must be finer than a step of the slowest curve."""
    keep = np.exp(-HOURS / 24 / last)
    move = norm.pdf((STATES - keep * STATES[:, None]) / np.sqrt(1 - keep**2))
    return move / move.sum(1, keepdims=True)


def every_pair(begun, open_, grid, spreads, echoes=True):
    """All the values that we try: the usual rate [1/h], the spread, the effect, the fade."""
    usual = np.log(begun.sum() / open_.sum())
    fades = grid["fades"]
    fades = logs(**fades) if isinstance(fades, dict) else fades
    pairs = [(e, f) for e in logs(**grid["effects"]) for f in fades] if echoes else []
    return np.array(
        [
            (usual + level, spread, effect, fade)
            for level in np.arange(*grid["levels"])
            for spread in spreads
            for effect, fade in [(0, fades[0]), *pairs]
        ]
    )


def chances(begun, ended, open_, tries, states=STATES):
    """The log chance of what each hour shows, for each try and state of the curve."""
    n = len(begun) // PER * PER
    level, spread, effect, fade = tries.T
    heard = {f: echo(ended[None], f)[0, :n] for f in np.unique(fade)}
    rate = np.exp(level[:, None] + spread[:, None] * states)
    hours = open_[:n].reshape(-1, PER).sum(1)
    extra = {f: (e * open_[:n]).reshape(-1, PER).sum(1) for f, e in heard.items()}
    which = {f: fade == f for f in heard}

    def at(hour):
        out = -rate * hours[hour]
        for f, mine in which.items():
            out[mine] -= effect[mine, None] * extra[f][hour]
        for c in np.flatnonzero(begun[hour * PER : (hour + 1) * PER]) + hour * PER:
            for f, mine in which.items():
                out[mine] += begun[c] * np.log(
                    rate[mine] + effect[mine, None] * heard[f][c]
                )
        return out

    return at, n // PER


def forward(at, count, tries, last, keep=()):
    """The log chance of each hour given those before, and what we believe of the curve
    after the hours in `keep`."""
    move, belief = steps(last), np.tile(START, (len(tries), 1))
    total, beliefs = np.empty((len(tries), count)), {}
    for t in range(count):
        log = at(t)
        top = log.max(1, keepdims=True)
        belief = (belief @ move) * np.exp(log - top)
        norm_ = belief.sum(1, keepdims=True)
        belief /= norm_
        total[:, t] = top[:, 0] + np.log(norm_[:, 0])
        if t in keep:
            beliefs[t] = belief
    return total, beliefs


def explore(c, last):
    """For all drifting tries, or for all the ones with a constant usual rate if there is
    no `last`: the log chance of each tenth of the record given the days before it, and that
    of the other nine tenths without it."""
    tries = tried(c, last is not None)
    still = last is None
    at, count = chances(*c, tries, np.zeros(1) if still else STATES)
    block = np.arange(count) * CONFIG["blocks"] // count
    edges = np.searchsorted(block, np.arange(CONFIG["blocks"] + 1))
    each = lambda total: np.stack(
        [total[:, a:b].sum(1) for a, b in zip(edges[:-1], edges[1:], strict=True)], -1
    )
    if still:
        its = each(np.hstack([at(t) for t in range(count)]))
        return its, its.sum(1, keepdims=True) - its
    total, beliefs = forward(at, count, tries, last, edges - 1)
    beliefs[-1] = np.tile(START, (len(tries), 1))  # before the first hour
    later, move = backward(at, count, tries, last, edges), steps(last)
    its, rest = each(total), np.empty((len(tries), CONFIG["blocks"]))
    for b, (start, stop) in enumerate(zip(edges[:-1], edges[1:], strict=True)):
        # the curve goes on through the hidden tenth, and nobody looks
        belief = beliefs[start - 1] @ np.linalg.matrix_power(move, stop - start)
        log, back = later[stop]
        rest[:, b] = its[:, :b].sum(1) + log + np.log((belief * back).sum(1))
    return its, rest


def backward(at, count, tries, last, keep):
    """The chance of all the hours from the ones in `keep` on, by the state of the curve in
    the hour before: its largest logarithm, and the rest."""
    move, back = steps(last), np.ones((len(tries), len(STATES)))
    log, out = np.zeros(len(tries)), {count: (np.zeros(len(tries)), back)}
    for t in range(count - 1, -1, -1):
        here = at(t)
        top = here.max(1, keepdims=True)
        back = (np.exp(here - top) * back) @ move.T
        high = back.max(1, keepdims=True)
        back = back / high
        log = log + top[:, 0] + np.log(high[:, 0])
        if t in keep:
            out[t] = log, back
    return out


def tried(c, drifts):
    name, spreads = ("drifting", SPREADS) if drifts else ("steady", [0])
    return every_pair(c[0], c[2], CONFIG[name], spreads)


def gains(c):
    """What the best echo and the best drift gain over a constant rate."""
    b, e, o = (v[None] for v in c)
    flat = log_chance(b, o, [], *best(b, o, []))
    return dict(after=best_echo(b, e, o)[0] - flat, drift=best_drift(c) - flat)


def best_echo(b, e, o):
    """The log chance of the best echo, its effect and its fade."""
    fits = []
    for fade in logs(**CONFIG["steady"]["fades"]):
        heard = [echo(e, fade)]
        fit = best(b, o, heard)
        fits.append((log_chance(b, o, heard, *fit), fit[1][0], fade))
    return max(fits)


def best_drift(c):
    tries = every_pair(c[0], c[2], CONFIG["drifting"], SPREADS, echoes=False)
    at, count = chances(*c, tries)
    return max(forward(at, count, tries, last)[0].sum(1).max() for last in LASTS)


def without(seed, open_, level):
    """The same for a made machine whose leaks come at a constant rate."""
    begun = np.random.default_rng(seed).poisson(level * open_).astype(float)
    return gains((begun, begun, open_))


def compared(steady, drifting, c):
    """For each model its best fit, its ranges, and its gain over a constant rate on each
    tenth of the record when its numbers come from the other nine. `steady` and `drifting`
    hold what `explore` says, for each time that a curve remembers."""
    out, hidden = {}, {}
    for name in MODELS:
        drifts = name in ("drift", "both")
        tries = tried(c, drifts)
        mine = (tries[:, 2] > 0) == (name in ("after", "both"))
        its, rest = (v[:, mine] for v in (drifting if drifts else steady))
        mine = tries[mine]
        total = its.sum(2)
        law = law_of(total)
        i, j = np.unravel_index(total.argmax(), total.shape)
        columns = dict(
            level=24 * np.exp(mine[:, 0]),
            spread=mine[:, 1],
            effect=mine[:, 2],
            fade=mine[:, 3],
        )
        out[name] = dict(
            top=total.max(),
            best={k: v[j] for k, v in columns.items()},
            ends={k: ends(v, law.sum(0)) for k, v in columns.items()},
        )
        # a constant rate has no curve: any memory will do
        out[name]["best"]["last"] = LASTS[i]
        if drifts:
            out[name]["ends"]["last"] = ends(LASTS, law.sum(1))
            out[name]["by_last"] = law.sum(1)
        hidden[name] = np.array(
            [
                np.log((law_of(rest[:, :, b]) * np.exp(its[:, :, b])).sum())
                for b in range(CONFIG["blocks"])
            ]
        )
    flat = out["flat"]["top"]
    for name, fit in out.items():
        fit["gain"] = fit.pop("top") - flat
        fit["blocks"] = hidden[name] - hidden["flat"]
        fit["hidden"] = fit["blocks"].sum()
    return out


def smooth(c, tries, last):
    """The curve from all the leaks, before and after: its middle and its range, a day."""
    at, count = chances(*c, tries[None])
    _, beliefs = forward(at, count, tries[None], last, range(count))
    move, back = steps(last), np.ones(len(STATES))
    rate = 24 * np.exp(tries[0] + tries[1] * STATES)
    out = np.empty((count, 3))
    for t in range(count - 1, -1, -1):
        p = beliefs[t][0] * back
        out[t] = np.interp([TAILS[0], 0.5, TAILS[1]], p.cumsum() / p.sum(), rate)
        log = at(t)[0]
        back = move @ (np.exp(log - log.max()) * back)
        back /= back.max()
    return out.T


def uneven(begun, open_):
    """How much more the counts of a window scatter than they would at a constant rate."""
    rate, rows = begun.sum() / open_.sum(), []
    for days in CONFIG["windows"]:
        w = round(days * DAY / FINE)
        n = len(begun) // w * w
        k, mean = (
            begun[:n].reshape(-1, w).sum(1),
            rate * open_[:n].reshape(-1, w).sum(1),
        )
        rows.append(dict(days=days, ratio=((k - mean) ** 2).sum() / mean.sum()))
    return rows


def made(open_, law, seed, contest):
    """One record with our hours of clear view from one of our answers: what 27.2 and 27.4
    would find in it, and how unevenly its leaks come."""
    rng = np.random.default_rng(seed)
    keep = np.exp(-FINE / DAY / law["last"])
    fade = np.exp(-FINE / 60 / law["fade"])
    x, heard = rng.normal(), 0.0
    begun = np.zeros(len(open_))
    moves = rng.normal(size=len(open_)) * np.sqrt(1 - keep**2)
    for t, hours in enumerate(open_):
        rate = law["level"] / 24 * np.exp(law["spread"] * x) + law["effect"] * heard
        begun[t] = min(rng.poisson(rate * hours), 1)  # a cell holds one leak at most
        heard = heard * fade + (1 - fade) / (FINE / 60) * begun[t]
        x = keep * x + moves[t]
    at = np.cumsum(open_)[begun > 0]
    if len(at) < CONFIG["fewest"]:
        return None
    pause = np.diff(np.r_[at, open_.sum()])
    shape = weibull(
        np.maximum(pause, FINE / 60 / 2), np.r_[np.ones(len(at) - 1, bool), False]
    )[0]
    found = dict(
        shape=shape,
        leaks=len(at),
        effect=best_echo(begun[None], begun[None], open_[None])[1],
        uneven=[u["ratio"] for u in uneven(begun, open_)],
    )
    if contest:  # a drift against an echo, which takes long
        found["gains"] = gains((begun, begun, open_))
    return found


def ahead(c):
    """The chance of a leak in the next day, from the days before only: by all the drifts
    that we try, each as likely as it made what we saw, by the count of the last days, and
    by that of all days so far. Nobody knows yet when a leak could be noticed in the next
    day, so the drift takes the mean of the last days."""
    tries = every_pair(c[0], c[2], CONFIG["drifting"], SPREADS, echoes=False)
    at, count = chances(*c, tries)
    begun, open_ = (v[: count * PER].reshape(-1, PER).sum(1) for v in (c[0], c[2]))
    width, back = round(CONFIG["ahead"]["hours"] / HOURS), CONFIG["ahead"]["back"]
    days = range(back * width, count - width, width)
    rate = np.exp(tries[:, :1] + tries[:, 1:2] * STATES)
    chance, none = np.empty((2, len(LASTS), len(tries), len(days)))
    for i, last in enumerate(LASTS):
        total, beliefs = forward(at, count, tries, last, [t - 1 for t in days])
        move = steps(last)
        for d, t in enumerate(days):
            free = np.ones_like(rate)
            usual = np.exp(-rate * open_[t - back * width : t].mean())
            for _ in range(width):
                free = (usual * free) @ move.T
            chance[i, :, d] = total[:, :t].sum(1)
            none[i, :, d] = (beliefs[t - 1] * free).sum(1)
    rows = []
    for d, t in enumerate(days):
        flat = begun[:t].sum() / t * width
        week = (begun[t - back * width : t].sum() + CONFIG["ahead"]["more"]) / back
        rows.append(
            dict(
                day=t / width,
                week=1 - np.exp(-week),
                seen=bool(begun[t : t + width].sum()),
                drift=1 - (law_of(chance[:, :, d]) * none[:, :, d]).sum(),
                flat=1 - np.exp(-flat),
            )
        )
    seen = np.array([r["seen"] for r in rows], float)
    brier = {
        k: ((np.array([r[k] for r in rows]) - seen) ** 2).mean()
        for k in ("drift", "week", "flat")
    }
    return dict(rows=rows, brier=brier, seen=seen.mean())


def tell_apart(pool, open_, name, law, leaks, rng):
    """What the methods find in many records made by one of our answers. Echo and drift are
    both fitted only to records with about as many leaks as the real one."""
    seeds = rng.integers(2**32, size=CONFIG["made"])
    job = partial(made, open_, law)
    rows = list(pool.map(job, seeds, [False] * len(seeds)))
    low, high = (leaks * k for k in CONFIG["alike"])
    like = [
        s for s, r in zip(seeds, rows, strict=True) if r and low <= r["leaks"] <= high
    ]
    if name in ("after", "drift"):
        like = like[: CONFIG["contests"]]
        contest = [r["gains"] for r in pool.map(job, like, [True] * len(like))]
    else:
        contest = []
    rows = [r for r in rows if r]
    middle = lambda key: np.quantile(
        [r[key] for r in rows], [TAILS[0], 0.5, TAILS[1]], axis=0
    )
    return dict(
        {k: middle(k) for k in ("shape", "leaks", "effect", "uneven")},
        like=sum(low <= r["leaks"] <= high for r in rows) / len(rows),
        gains=contest,
    )


if __name__ == "__main__":
    site = load()
    leaks = by_machine(site)
    names = [str(s) for s in site["sources"]]
    every = np.stack(cells(leaks, len(site["on"])), 1)
    with ProcessPoolExecutor() as pool:
        jobs = [(k, last) for k in range(len(names)) for last in (None, *LASTS)]
        runs = list(
            pool.map(explore, [every[k] for k, _ in jobs], [last for _, last in jobs])
        )
        machines = []
        for k, name in enumerate(names):
            steady, *drifting = [
                r for r, (j, _) in zip(runs, jobs, strict=True) if j == k
            ]
            machines.append(
                dict(
                    name=name,
                    leaks=every[k][0].sum(),
                    fits=compared(
                        [v[None] for v in steady],
                        [np.array(v) for v in zip(*drifting, strict=True)],
                        every[k],
                    ),
                    uneven=uneven(every[k][0], every[k][2]),
                )
            )
        tank, c = machines[-1]["fits"], every[-1]
        rng = np.random.default_rng(CONFIG["seed"])
        usual = c[0].sum() / c[2].sum()
        null = pool.map(
            partial(without, open_=c[2], level=usual),
            rng.integers(2**32, size=CONFIG["without"]),
        )
        null = list(null)
        shown = {
            name: tell_apart(pool, c[2], name, tank[name]["best"], c[0].sum(), rng)
            for name in MODELS
        }
    b = tank["drift"]["best"]
    tries = np.array([np.log(b["level"] / 24), b["spread"], 0, b["fade"]])
    drawn = round(CONFIG["drawn"] / HOURS)
    low, middle, high = smooth(c, tries, b["last"])[:, ::drawn]
    week = round(7 * DAY / FINE)
    weeks = [
        dict(
            first=7 * i, leaks=c[0][a : a + week].sum(), hours=c[2][a : a + week].sum()
        )
        for i, a in enumerate(range(0, len(c[0]), week))
    ]
    save(
        "drift",
        dict(
            grid=dict(lasts=LASTS, spreads=SPREADS),
            machines=machines,
            tank=dict(
                usual=24 * usual,
                starts=leaks[-1][:, 0] / DAY,
                curve=dict(low=low, middle=middle, high=high),
                ahead=ahead(c),
                weeks=weeks,
                made=shown,
                without=null,
            ),
        ),
    )
