"""Tutorial 27.8: hundreds of sources, each seen a few times. Each borrows from the
others, and keeps what is its own."""

import numpy as np
from looks import all_looks
from scipy.special import betaln
from scipy.stats import beta, betabinom, norm
from site_record import TAILS, save

from geobench.tutorials.settings import read_settings


CONFIG = read_settings(__file__)
USUAL = np.linspace(*CONFIG["usual"][:2], int(CONFIG["usual"][2]))
ALIKE = np.geomspace(*CONFIG["alike"][:2], int(CONFIG["alike"][2]))
SPREADS = np.linspace(*CONFIG["spreads"][:2], int(CONFIG["spreads"][2]))
Z = norm.ppf(TAILS[1])


def visits():
    """A row for each visit to a source: looks within an hour saw the same leak. A visit
    saw the source if one of them did, and its rate is their mean."""
    table = all_looks()
    new = table.groupby("source").days.diff().fillna(np.inf) > CONFIG["apart"]
    table["visit"] = new.cumsum()
    return table.groupby("visit").agg(
        source=("source", "first"),
        days=("days", "first"),
        seen=("seen", "any"),
        rate=("rate", "mean"),
        east=("east", "first"),
        north=("north", "first"),
    )


def beta_law(k, n, listed=True):
    """The spread of the shares over all sources, as a + b visits with a share of a: the
    best one on a grid. With `listed`, it knows that a source without a find isn't there."""
    m, s = np.meshgrid(USUAL, ALIKE, indexing="ij")
    a, b = (m * s)[..., None], ((1 - m) * s)[..., None]
    chance = betaln(k + a, n - k + b) - betaln(a, b)
    if listed:
        chance = chance - np.log(-np.expm1(betaln(a, n + b) - betaln(a, b)))
    total = chance.sum(-1)
    i = np.unravel_index(total.argmax(), total.shape)
    return float(a[i][0]), float(b[i][0])


def size_law(source, y, count):
    """The mean of the logarithm of the rates, its spread between the sources and that
    within one, from the chance of all readings."""
    n = np.bincount(source, minlength=count)
    with np.errstate(invalid="ignore"):
        own = np.bincount(source, y, count) / n
    within = np.sqrt(((y - own[source]) ** 2).sum() / (len(y) - (n > 0).sum()))
    has = n > 0
    best = -np.inf
    for t in SPREADS:
        v = t**2 + within**2 / n[has]
        mean = (own[has] / v).sum() / (1 / v).sum()
        chance = -0.5 * (np.log(v) + (own[has] - mean) ** 2 / v).sum() - 0.5 * np.log(
            (1 / v).sum()
        )
        if chance > best:
            best, keep = chance, (mean, t)
    return dict(mean=keep[0], between=keep[1], within=within), own, n


def learned(table, count):
    """What the first days say of each source, alone and with the help of the others."""
    k = np.bincount(table.source, table.seen, count)
    n = np.bincount(table.source, minlength=count)
    on = k > 0
    a, b = beta_law(k[on], n[on])
    naive = beta_law(k[on], n[on], listed=False)
    found = table[table.seen & table.rate.gt(0)]
    law, own, plumes = size_law(
        found.source.to_numpy(), np.log(found.rate.to_numpy()), count
    )
    pull = law["between"] ** 2 / (
        law["between"] ** 2 + law["within"] ** 2 / np.maximum(plumes, 1)
    )
    middle = law["mean"] + np.where(
        plumes > 0, pull * (np.nan_to_num(own) - law["mean"]), 0
    )
    spread = np.where(plumes > 0, law["between"] * np.sqrt(1 - pull), law["between"])
    mean_rate = np.bincount(found.source, found.rate, count) / np.maximum(plumes, 1)
    return dict(
        mean_rate=mean_rate,
        on=on,
        k=k,
        n=n,
        a=a,
        b=b,
        naive=naive,
        law=law,
        own=own,
        plumes=plumes,
        middle=middle,
        spread=spread,
    )


def shares(fit):
    """The share of each source in four ways."""
    k, n, a, b = (fit[v] for v in ("k", "n", "a", "b"))
    on = fit["on"]
    return dict(
        own=(k + 0.5) / (n + 1),
        same=np.full(len(k), k[on].sum() / n[on].sum()),
        pooled=(k + a) / (n + a + b),
        naive=(k + fit["naive"][0]) / (n + sum(fit["naive"])),
    )


def judged(fit, later, rng):
    """The forecasts of the later visits: how many finds, which sources, how much gas."""
    count = len(fit["k"])
    k = np.bincount(later.source, later.seen, count)
    n = np.bincount(later.source, minlength=count)
    test = fit["on"] & (n > 0)
    score = {}
    for name, p in shares(fit).items():
        each = k * np.log(p) + (n - k) * np.log1p(-p)
        score[name] = dict(
            finds=(n * p)[test].sum(),
            chance=each[test].sum(),
            brier=(k * (1 - p) ** 2 + (n - k) * p**2)[test].sum() / n[test].sum(),
        )
    # does the count of finds lie in the 90 % range of each source?
    a, b = fit["k"] + fit["a"], fit["n"] - fit["k"] + fit["b"]
    low, high = betabinom.ppf(TAILS[0], n, a, b), betabinom.ppf(TAILS[1], n, a, b)
    inside = ((low <= k) & (k <= high))[test].mean()
    # the rate of a later plume
    found = later[later.seen & later.rate.gt(0)]
    s, y = found.source.to_numpy(), np.log(found.rate.to_numpy())
    use = fit["on"][s] & (fit["plumes"][s] > 0)
    s, y = s[use], y[use]
    law = fit["law"]
    sizes = dict(
        own=(fit["own"][s], np.sqrt(law["within"] ** 2 * (1 + 1 / fit["plumes"][s]))),
        same=(
            np.full(len(s), law["mean"]),
            np.full(len(s), np.hypot(law["within"], law["between"])),
        ),
        pooled=(fit["middle"][s], np.hypot(law["within"], fit["spread"][s])),
    )
    size = {
        name: dict(
            error=np.sqrt(((y - m) ** 2).mean()),
            chance=norm.logpdf(y, m, w).sum(),
            held=(np.abs(y - m) < Z * w).mean(),
        )
        for name, (m, w) in sizes.items()
    }
    once = fit["plumes"][s] == 1
    for name, (m, _) in sizes.items():
        size[name]["error_once"] = np.sqrt(((y - m) ** 2)[once].mean())
    return (
        dict(
            sources=int(test.sum()),
            visits=int(n[test].sum()),
            finds=int(k[test].sum()),
            score=score,
            inside=inside,
            sizes=size,
            plumes=len(y),
            once=int(once.sum()),
        ),
        k,
        n,
        test,
    )


def worst(fit, later, test, rng):
    """The sources with the most gas by each way of counting: what it promised of them, and
    what the later visits found, in kg/h over all visits, empty ones too."""
    count = len(fit["k"])
    # a plume without a rate says nothing of how much
    known = later[~later.seen | later.rate.gt(0)]
    gas = np.bincount(known.source, known.rate.where(known.seen, 0), count)
    n = np.bincount(known.source, minlength=count)
    # the pooled mean rate is that of a log-normal law: its middle, its doubt, its scatter
    size = dict(
        own=fit["mean_rate"],
        pooled=np.exp(
            fit["middle"] + (fit["spread"] ** 2 + fit["law"]["within"] ** 2) / 2
        ),
    )
    out = {}
    for name in ("own", "pooled"):
        share = (
            fit["k"] / np.maximum(fit["n"], 1) if name == "own" else shares(fit)[name]
        )
        promised = share * size[name]
        order = np.flatnonzero(test & (fit["plumes"] > 0) & (n > 0))
        order = order[np.argsort(-promised[order])][: CONFIG["top"]]
        draw = order[rng.integers(len(order), size=(CONFIG["draws"], len(order)))]
        rate = lambda i: (gas[i] / n[i]).mean(-1)
        out[name] = dict(
            sources=order,
            promised=promised[order].mean(),
            found=rate(order),
            ends=np.quantile(rate(draw), TAILS),
            visits=fit["n"][order].mean(),
            all=gas[order].sum(),
        )
    rest = test & (fit["plumes"] > 0) & (n > 0)
    out["usual"] = (gas[rest] / n[rest]).mean()
    return out


def made(fit, rng):
    """Lists like ours with shares that we chose: how far off is each way, and how often
    does its range hold the truth?"""
    c = CONFIG["made"]
    far, held = (
        {k: [] for k in ("own", "same", "pooled", "naive")},
        {k: [] for k in ("own", "pooled", "naive")},
    )
    for _ in range(c["repeats"]):
        p = rng.beta(fit["a"], fit["b"], c["sources"])
        n = np.full(c["sources"], c["visits"])
        k = rng.binomial(n, p)
        on = k > 0
        one = dict(on=on, k=k, n=n, naive=beta_law(k[on], n[on], listed=False))
        one["a"], one["b"] = beta_law(k[on], n[on])
        for name, guess in shares(one).items():
            far[name].append(((guess - p)[on] ** 2).mean())
        for name, (a, b) in dict(
            own=(0.5, 0.5), pooled=(one["a"], one["b"]), naive=one["naive"]
        ).items():
            low, high = (beta.ppf(t, (k + a)[on], (n - k + b)[on]) for t in TAILS)
            held[name].append(((low <= p[on]) & (p[on] <= high)).mean())
    return dict(
        error={k: np.sqrt(np.mean(v)) for k, v in far.items()},
        held={k: np.mean(v) for k, v in held.items()},
    )


if __name__ == "__main__":
    rng = np.random.default_rng(CONFIG["seed"])
    table = visits()
    count = table.source.max() + 1
    day = np.floor(table.days)
    last = np.unique(day)[CONFIG["cut"] - 1]
    early, later = table[day <= last], table[day > last]
    fit = learned(early, count)
    verdict, k, n, test = judged(fit, later, rng)
    top = worst(fit, later, test, rng)
    on = fit["on"]
    ways = shares(fit)
    a, b = fit["k"] + fit["a"], fit["n"] - fit["k"] + fit["b"]
    save(
        "many",
        dict(
            early=dict(
                visits=int(fit["n"][on].sum()),
                sources=int(on.sum()),
                once=int((fit["k"][on] == 1).sum()),
                few=np.bincount(fit["n"][on].astype(int)),
            ),
            law=dict(
                a=fit["a"],
                b=fit["b"],
                naive=fit["naive"],
                field=fit["a"] / (fit["a"] + fit["b"]),
                **fit["law"],
            ),
            sources=dict(
                number=np.flatnonzero(on),
                finds=fit["k"][on],
                visits=fit["n"][on],
                own=(fit["k"] / np.maximum(fit["n"], 1))[on],
                pooled=ways["pooled"][on],
                low=beta.ppf(TAILS[0], a, b)[on],
                high=beta.ppf(TAILS[1], a, b)[on],
                size_own=[None if np.isnan(v) else np.exp(v) for v in fit["own"][on]],
                size=np.exp(fit["middle"][on]),
                size_low=np.exp(fit["middle"] - Z * fit["spread"])[on],
                size_high=np.exp(fit["middle"] + Z * fit["spread"])[on],
                plumes=fit["plumes"][on],
                later=k[on],
                later_visits=n[on],
            ),
            judged=verdict,
            top=top,
            made=made(fit, rng),
        ),
    )
