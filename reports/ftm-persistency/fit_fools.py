"""Tutorial 26.5: sites that fool the detector again and again, and three ways to keep them
from looking like leaks that never stop. The leaks we look for are our own, at real pads."""

from functools import cache

import numpy as np
from counts import TAILS, save
from plant import HERE
from read_field import looks
from scipy.optimize import minimize
from scipy.special import expit, gammaln, logsumexp
from scipy.stats import beta as beta_law, betabinom, binom, rankdata
from watch import CONFIG as WATCH, is_plume

from geobench.tutorials.settings import read_settings


CONFIG = read_settings(__file__)
FIELD = read_settings(HERE / "read_field.py")
LOW, HIGH, COUNT = CONFIG["alarms"]
FALSE = np.geomspace(LOW, HIGH, int(COUNT))
SEEN = np.linspace(0, 1, CONFIG["points"] + 1)
PARTS = CONFIG["sectors"]


def sectors(toward, hit):
    """How many of a site's hits point into each part of the compass: (sites, parts)."""
    part = toward.astype(int) * PARTS // WATCH["plume"]["directions"]
    return np.stack([(hit & (part == p)).sum(0) for p in range(PARTS)], -1)


def counted(read, toward, noise, look):
    """Of each site: hits for gas, hits for its mirror image, and where the first point."""
    hit = read > FIELD["line"] * noise[:, None]
    hit, toward = hit[:, look], toward[look]
    return hit[0].sum(0), hit[1].sum(0), sectors(toward, hit[0])


def one_way(where, strength, base):
    """log P(directions of a site's hits), if each site has directions it prefers: the
    smaller `strength`, the more they agree. (Dirichlet-multinomial law.)"""
    a, n = strength * base, where.sum(-1)
    return (
        gammaln(strength)
        - gammaln(strength + n)
        + (gammaln(a + where) - gammaln(a)).sum(-1)
    )


def fit_common(k, n):
    """One rate of false alarms for all places."""
    return k.sum() / (n * len(k))


@cache
def hits_given(n):
    """P(k hits of n | share of looks with a leak that we see, site's own rate of false
    alarms), for every k: (k, seen, false)."""
    hit = SEEN[:, None] + (1 - SEEN[:, None]) * FALSE
    return binom.pmf(np.arange(n + 1)[:, None, None], n, np.minimum(hit, 1.0))


def chances(k, mirror, where, n, p, real, ways):
    """log P(all we know of a site) if it never leaks, (sites,), and for each share of looks
    with a leak that we see, (sites, seen). Sums over the site's own false alarms."""
    a, b, c = np.exp(p[:3])
    law = beta_law.pdf(FALSE, a, b) * FALSE
    law = law / law.sum()
    pairs, site = np.unique(np.stack([k, mirror]), axis=1, return_inverse=True)
    weight = np.broadcast_to(law, (pairs.shape[1], len(law)))
    if "mirror" in ways:
        weight = law * betabinom.pmf(pairs[1][:, None], n, c * FALSE, c * (1 - FALSE))
    fits = np.einsum("usf, uf -> us", hits_given(n)[pairs[0]], weight)
    fits = np.log(np.maximum(fits, np.finfo(float).tiny))[site]
    never, leaks = fits[:, 0], fits[:, 1:]
    if "ways" in ways:
        never = never + one_way(where, np.exp(p[4]), np.ones(PARTS) / PARTS)
        leaks = leaks + one_way(where, real.sum(), real / real.sum())[:, None]
    return never, leaks


def learn(k, mirror, where, n, real, ways):
    """The law of the sites' own false alarms and the part of all sites that leak, from the
    sites themselves. Nobody tells us which ones leak."""

    def misfit(p):
        never, leaks = chances(k, mirror, where, n, p, real, ways)
        part = expit(p[3])
        some = logsumexp(leaks, axis=1) - np.log(leaks.shape[1])
        return -np.logaddexp(np.log1p(-part) + never, np.log(part) + some).sum()

    # a number of a channel that we don't use stays where it is
    start = np.array(CONFIG["start"])
    free = [0, 1, 3] + [2] * ("mirror" in ways) + [4] * ("ways" in ways)

    def whole(q):
        p = start.copy()
        p[free] = q
        return p

    best = minimize(
        lambda q: misfit(whole(q)),
        start[free],
        method="Nelder-Mead",
        options=CONFIG["stop"],
    )
    assert best.success, best.message
    return whole(best.x)


def judged(k, mirror, where, n, p, real, ways):
    """For each site: the log odds that it leaks, and the range and the middle of the share of
    looks with a leak that we see, if it does."""
    never, leaks = chances(k, mirror, where, n, p, real, ways)
    part = expit(p[3])
    some = logsumexp(leaks, axis=1) - np.log(leaks.shape[1])
    odds = np.log(part) + some - np.log1p(-part) - never
    weight = np.exp(leaks - logsumexp(leaks, axis=1, keepdims=True)).cumsum(1)
    at = [
        SEEN[1:][np.clip((weight < t).sum(1), 0, len(SEEN) - 2)]
        for t in (TAILS[0], 0.5, TAILS[1])
    ]
    return odds, np.array(at)


def common(k, n, false, part):
    """The same with one rate of false alarms for all sites (tutorial 26.2)."""
    hit = SEEN + (1 - SEEN) * false
    fits = binom.logpmf(k[:, None], n, hit)
    some = logsumexp(fits[:, 1:], axis=1) - np.log(len(SEEN) - 1)
    return np.log(part) + some - np.log1p(-part) - fits[:, 0]


def sorts(score, truth):
    """How often a score puts a leak of ours above another pad, where a tie counts as half,
    and how many leaks it finds if it may let through some of the others."""
    others = np.sort(score[~truth])[::-1]
    n1, n0 = truth.sum(), (~truth).sum()
    return dict(
        pairs=(rankdata(score)[truth].sum() - n1 * (n1 + 1) / 2) / (n1 * n0),
        found={
            str(share): (score[truth] > others[int(share * n0)]).mean()
            for share in CONFIG["allowed"]
        },
    )


def scores(odds, truth, groups):
    """How well the log odds sort our leaks from the other pads, and if the chance means
    what it says."""
    chance = expit(odds)
    called = chance >= CONFIG["surest"]
    edges = CONFIG["bins"]
    which = np.clip(np.searchsorted(edges, chance, "right") - 1, 0, len(edges) - 2)
    return dict(
        **sorts(odds, truth),
        called=called.sum(),
        right=(called & truth).sum(),
        wrong=(called & ~truth).sum(),
        by_kind=[(called[truth][g]).mean() for g in groups],
        says=[
            dict(
                low=edges[b],
                high=edges[b + 1],
                sites=(which == b).sum(),
                mean=chance[which == b].mean() if (which == b).any() else None,
                leaks=truth[which == b].mean() if (which == b).any() else None,
            )
            for b in range(len(edges) - 1)
        ],
    )


if __name__ == "__main__":
    with np.load(HERE / "fits/field.npz") as f:
        field = dict(f)
    with np.load(HERE / "fits/field_planted.npz") as f:
        ours = dict(f)
    with np.load(HERE / "fits/well.npz") as f:
        hit = f["leaking"] & f["usable"] & is_plume(f["well"], f["noise"])
        real = sectors(f["toward"][:, None], hit[:, None])[0] + CONFIG["grow"]
    pad = field["pad"]
    noise, look = looks(field["read"], pad)
    n = int(look.sum())
    k, mirror, where = counted(field["read"], field["toward"], noise, look)
    k1, mirror1, where1 = counted(
        ours["read"].transpose(1, 2, 0), ours["toward"].T, noise, look
    )
    # the pads as they are, but those with a leak of ours as they are with it
    truth = np.zeros(pad.sum(), bool)
    truth[ours["pad"]] = True
    hits, mirrors, ways = k[pad].copy(), mirror[pad].copy(), where[pad].copy()
    hits[truth] = k1[np.argsort(ours["pad"])]
    mirrors[truth] = mirror1[np.argsort(ours["pad"])]
    ways[truth] = where1[np.argsort(ours["pad"])]
    order = np.argsort(ours["pad"])
    shares, rates = ours["share"][order], ours["rate"][order]
    kinds = [(s, r) for s in np.unique(shares) for r in np.unique(rates)]
    groups = [(shares == s) & (rates == r) for s, r in kinds]
    alpha = fit_common(k[~pad], n)
    out, odds, ranges = {}, {}, {}
    used = dict(own=(), ways=("ways",), mirror=("mirror",), all=("mirror", "ways"))
    law = {}
    for name, channels in used.items():
        law[name] = learn(hits, mirrors, ways, n, real, channels)
        odds[name], ranges[name] = judged(
            hits, mirrors, ways, n, law[name], real, channels
        )
    odds["common"] = common(hits, n, alpha, expit(law["all"][3]))
    # the share of the looks on which our leaks were on and seen
    seen = (
        (ours["on"] & (ours["read"][:, 0] > FIELD["line"] * noise))[:, look].mean(1)
    )[order]
    for name, c in odds.items():
        out[name] = scores(c, truth, groups)
        if name in ranges:
            low, _, high = ranges[name][:, truth]
            out[name]["holds"] = np.mean((low <= seen) & (seen <= high))
            out[name]["part"] = expit(law[name][3])
    # the simplest rival: hits less mirror hits. It sorts, but it is no chance
    out["less"] = sorts(hits - mirrors, truth)
    # do the directions still help if we know nothing of the winds here?
    calm = np.full(PARTS, real.sum() / PARTS)
    p = learn(hits, mirrors, ways, n, calm, used["all"])
    even = judged(hits, mirrors, ways, n, p, calm, used["all"])[0]
    out["even"] = scores(even, truth, groups)
    agree = lambda w: np.corrcoef(k[w], mirror[w])[0, 1]
    save(
        "fools",
        dict(
            looks=n,
            pads=pad.sum(),
            line=FIELD["line"],
            alpha=alpha,
            at_pads=k[pad].mean() / n,
            mirror_at_pads=mirror[pad].mean() / n,
            mirror_at_empties=mirror[~pad].mean() / n,
            agree=dict(pads=agree(pad), empties=agree(~pad)),
            hits=dict(pads=k[pad], empties=k[~pad]),
            expected=binom.pmf(np.arange(n + 1), n, alpha) * (~pad).sum(),
            sites=dict(
                hits=hits,
                mirrors=mirrors,
                before=k[pad],
                mirror_before=mirror[pad],
                leak=truth.astype(int),
                ways=ways,
            ),
            planted=dict(
                count=truth.sum(),
                see=[
                    (ours["read"][:, 0] > FIELD["line"] * noise)[
                        (ours["on"] & look) & (ours["rate"] == r)[:, None]
                    ].mean()
                    for r in np.unique(rates)
                ],
                kinds=kinds,
            ),
            methods=out,
            real_ways=real,
        ),
    )
