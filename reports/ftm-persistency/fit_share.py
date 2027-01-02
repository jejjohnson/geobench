"""Tutorial 26.1: a share from k of n looks, how sure it is, and which sources are at the
top of a list."""

import numpy as np
from counts import CONFIG as COUNTS, METHODS, TAILS, bayes, holds, save, well
from looks import all_looks
from scipy.optimize import minimize
from scipy.stats import betabinom, norm

from geobench.tutorials.settings import read_settings


CONFIG = read_settings(__file__)


def short_records(hit, rng):
    """Short records cut from the long one: the shares, and how often each range holds the
    share of the whole."""
    n, whole = CONFIG["looks"], hit.mean()
    drawn = np.array(
        [rng.choice(hit, n, replace=False).sum() for _ in range(CONFIG["draws"])]
    )
    in_a_row = np.array([hit[s : s + n].sum() for s in range(len(hit) - n + 1)])
    out = {}
    for name, k in (("drawn", drawn), ("in_a_row", in_a_row)):
        kept = {}
        for method, of in METHODS.items():
            low, high = of(k, n)
            kept[method] = np.mean((low <= whole) & (whole <= high))
        out[name] = dict(
            counts=np.bincount(k, minlength=n + 1) / len(k),
            range=np.quantile(k / n, [*TAILS[:1], 0.5, *TAILS[1:]]),
            ends=[k.min() / n, k.max() / n],
            holds=kept,
        )
    return out


def halves(table):
    """For each source with looks on enough days: hits and looks on the first half of its
    days, and on the second. Only if the first half saw it: the others are in the table
    because their second half did."""
    rows = []
    for _, g in table.groupby("source"):
        day = np.floor(g.days.to_numpy())
        each = np.unique(day)
        if len(each) < CONFIG["days_at_least"]:
            continue
        first, seen = np.isin(day, each[: len(each) // 2]), g.seen.to_numpy(bool)
        if seen[first].any():
            rows.append(
                [seen[first].sum(), first.sum(), seen[~first].sum(), (~first).sum()]
            )
    return np.array(rows)


def common_prior(k, n):
    """The beta law of the shares of all sources that explains their counts best. We only
    have those with a hit, so each count's chance is that among counts above zero."""
    a, b = np.exp(
        minimize(
            lambda p: (
                np.log1p(-betabinom.pmf(0, n, *np.exp(p)))
                - betabinom.logpmf(k, n, *np.exp(p))
            ).sum(),
            np.zeros(2),
            method="Nelder-Mead",
        ).x
    )
    return float(a), float(b)


def second_half(rows, rng):
    """Forecast the second half of each record from the first: the share as it is, and the
    share drawn towards that of the other sources."""
    k, n, later, looks = rows.T
    of = np.arange(len(k))
    prior = np.array([common_prior(k[of != i], n[of != i]) for i in of])
    a, b = prior.T
    guesses = dict(
        share=k / n,
        bayes=(k + COUNTS["prior"][0]) / (n + sum(COUNTS["prior"])),
        common=(k + a) / (n + a + b),
        same=np.array([k[of != i].sum() / n[of != i].sum() for i in of]),
    )
    # the mean of (forecast − result)² over the looks of the second half
    score = lambda p: (later * (1 - p) ** 2 + (looks - later) * p**2) / looks
    groups = {}
    for name, which in (("some", k < n), ("all", k == n)):
        groups[name] = dict(
            sources=which.sum(),
            looks=np.median(n[which]),
            later=later[which].sum() / looks[which].sum(),
            common=(guesses["common"] * looks)[which].sum() / looks[which].sum(),
        )
    # a range for the second half, and how often an honest one of that kind holds
    a, b = COUNTS["prior"]
    low, high = (betabinom.ppf(t, looks, k + a, n - k + b) for t in TAILS)
    made = betabinom.rvs(
        looks, k + a, n - k + b, size=(CONFIG["copies"], len(k)), random_state=rng
    )
    resampled = rng.integers(len(k), size=(CONFIG["resamples"], len(k)))
    gain = score(guesses["share"]) - score(guesses["common"])
    return dict(
        sources=len(k),
        prior=common_prior(k, n),
        brier={name: score(p).mean() for name, p in guesses.items()},
        gain=np.quantile(gain[resampled].mean(1), TAILS),
        groups=groups,
        holds=np.mean((low <= later) & (later <= high)),
        honest=np.mean((low <= made) & (made <= high)),
    )


if __name__ == "__main__":
    rng = np.random.default_rng(CONFIG["seed"])
    record = well()
    on = record["leaking"]
    hit = record["hit"][on]
    shares = np.linspace(0, 1, CONFIG["shares"] + 2)[1:-1]
    table = all_looks()
    each = table.groupby("source").seen.agg(["sum", "size"]).to_numpy(int)
    zeros = np.array(CONFIG["nothing"])
    some = np.array(CONFIG["widths"])
    k, n = hit.sum(), len(hit)
    save(
        "share",
        dict(
            days=record["days"][on],
            hit=hit.astype(int),
            # the share after every pass, and its range
            so_far=np.array(bayes(hit.cumsum(), np.arange(1, n + 1))),
            z=norm.ppf(TAILS[1]),
            passes=n,
            hits=k,
            whole={m: of(k, n) for m, of in METHODS.items()},
            short=short_records(hit, rng),
            curves=dict(
                shares=shares,
                **{
                    m: {str(c): holds(m, c, shares) for c in CONFIG["lengths"]}
                    for m in METHODS
                },
            ),
            nothing=dict(looks=zeros, most=bayes(0 * zeros, zeros)[1]),
            widths=dict(
                looks=some,
                half=np.ptp([*bayes(some * k / n, some)], axis=0) / 2,
            ),
            sources=dict(
                count=len(each),
                looks=len(table),
                pairs=each,
                always=(each[:, 0] == each[:, 1]).sum(),
                always_looks=np.median(each[each[:, 0] == each[:, 1], 1]),
                half=second_half(halves(table), rng),
            ),
        ),
    )
