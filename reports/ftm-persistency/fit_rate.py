"""Tutorial 26.3: from a share of looks to events a day, when the two are the same, and what
happens when somebody counts the starts that a satellite happens to see."""

import numpy as np
from counts import CONFIG as COUNTS, TAILS, bayes, save, well
from looks import all_looks
from plumax.population import EmissionCatalog, EmissionEvent, fit_poisson_rate
from scipy.stats import binom, poisson

from geobench.tutorials.settings import read_settings


CONFIG = read_settings(__file__)
HOURS = 24.0


def starts(hit):
    """Hits that follow an empty look. The first look counts as a start if it is a hit."""
    return int(hit[0]) + int((hit[1:] & ~hit[:-1]).sum())


def thinned(record):
    """The starts that we'd count at the well if the satellite came less often."""
    here = record["leaking"] & record["usable"]
    hit, out = record["hit"][here], []
    for m in CONFIG["keep"]:
        cuts = [hit[s::m] for s in range(m)]
        out.append(
            dict(
                every=m,
                looks=np.mean([len(c) for c in cuts]),
                starts=np.mean([starts(c) for c in cuts]),
                share=np.mean([c.mean() for c in cuts]),
            )
        )
    return dict(hit=hit.astype(int), kept=out)


def by_gap(table):
    """New leaks a day, if a hit after an empty look were a new leak, by the time between
    the two looks."""
    after, gap, empty = [], [], []
    for _, g in table.groupby("source"):
        seen = g.seen.to_numpy(bool)
        gap.append(np.diff(g.days))
        empty.append(~seen[:-1])
        after.append(seen[1:])
    after, gap, empty = (np.concatenate(x) for x in (after, gap, empty))
    out, edges = [], CONFIG["gaps"]
    for low, high in zip(edges[:-1], edges[1:], strict=True):
        which = empty & (gap > low) & (gap <= high)
        out.append(
            dict(
                gap=np.median(gap[which]),
                pairs=which.sum(),
                new=after[which].sum(),
                share=after[which].mean(),
                rate=after[which].sum() / gap[which].sum(),
            )
        )
    return out


def events(count):
    """A catalogue of `count` leaks. Only how many there are matters here."""
    one = EmissionEvent(
        x=0.0, y=0.0, time=0.0, emission_rate=1.0, emission_std=0.1, tier="I"
    )
    return EmissionCatalog.from_events([one] * int(count))


def leaks(days, last):
    """Distinct leaks behind plumes on these days. One leak explains every plume up to
    `last` days after its first one, and no later plume."""
    count, first = 0, -np.inf
    for day in days:
        if day - first > last:
            count, first = count + 1, day
    return count


def watch(days, last):
    """Days in which the beginning of a leak would show in at least one look, and the same
    with every look counted by its chance to see. A leak that `m` looks can see is missed by
    all of them with the chance (1 - p)^m."""
    edges = np.sort(np.r_[days - last, days])
    middle, width = (edges[1:] + edges[:-1]) / 2, np.diff(edges)
    looks = ((days[:, None] > middle) & (days[:, None] - last < middle)).sum(0)
    missed = (1 - CONFIG["seen_again"]) ** looks
    return width[looks > 0].sum(), ((1 - missed) * width).sum()


def rate_of(days, seen, spell):
    """Starts a day of a source that leaks for `spell` hours at a time: plumax's rate, for
    the time that the looks really watch. Hours that two looks cover count once, and so
    does a leak that two looks can have seen."""
    last = spell / HOURS
    hits = leaks(days[seen], last)
    covered, watched = watch(days, last)
    fit = fit_poisson_rate(events(hits), area=1.0, duration=watched)
    return dict(
        spell=spell,
        leaks=hits,
        covered=covered,
        watched=watched,
        shape=fit.alpha,
        scale=fit.beta,
        rate=fit.rate_mean,
        range=fit.credible_interval(COUNTS["level"]),
    )


def made(rng):
    """Made sources with a known rate. Does the range for the rate hold it, as the leaks
    last longer and longer against the gap between two looks?"""
    c, out = CONFIG["trial"], []
    share, n = c["share"], c["looks"]
    for spell in c["spells"]:
        # a day is one gap here. Leaks begin `share / spell` times a gap, and a look sees the
        # source as it was at the last look with the chance that nothing has changed since
        stay = np.exp(-1 / (spell * (1 - share)))
        on = rng.random((c["records"], n)) < share
        for k in range(1, n):
            kept = rng.random(c["records"]) < stay
            on[kept, k] = on[kept, k - 1]
        seen = on & (rng.random(on.shape) < CONFIG["seen_again"])
        hits, true = seen.sum(1), share / spell
        kinds = {
            k: fit_poisson_rate(
                events(k), area=1.0, duration=n * CONFIG["seen_again"] * spell
            ).credible_interval(COUNTS["level"])
            for k in np.unique(hits)
        }
        low, high = np.array([kinds[k] for k in hits]).T
        counted = np.array([starts(h) for h in seen]) / n
        out.append(
            dict(
                spell=spell,
                true=true,
                middle=np.median(hits) / (n * CONFIG["seen_again"] * spell),
                spread=np.quantile(hits / (n * CONFIG["seen_again"] * spell), TAILS),
                holds=np.mean((low <= true) & (true <= high)),
                counted=np.median(counted),
            )
        )
    return out


if __name__ == "__main__":
    rng = np.random.default_rng(CONFIG["seed"])
    table = all_looks()
    one = table[table.source == CONFIG["source"]]
    days, seen = one.days.to_numpy(), one.seen.to_numpy(bool)
    hits, looks = int(seen.sum()), len(seen)
    k = np.arange(CONFIG["events"])
    limit = poisson.pmf(k, CONFIG["expected"])
    pieces = [binom.pmf(k, n, CONFIG["expected"] / n) for n in CONFIG["pieces"]]
    save(
        "rate",
        dict(
            expected=CONFIG["expected"],
            events=k,
            poisson=limit,
            pieces=[
                dict(looks=n, chances=p, apart=abs(p - limit).sum() / 2)
                for n, p in zip(CONFIG["pieces"], pieces, strict=True)
            ],
            well=thinned(well()),
            gaps=by_gap(table),
            source=dict(
                name=CONFIG["source"],
                days=days,
                seen=seen.astype(int),
                hits=hits,
                looks=looks,
                share=hits / looks,
                range=bayes(hits, looks),
                seen_again=CONFIG["seen_again"],
                on=hits / looks / CONFIG["seen_again"],
                rates=[rate_of(days, seen, s) for s in CONFIG["other_spells"]],
                used=rate_of(days, seen, CONFIG["spell"]),
            ),
            trial=dict(
                share=CONFIG["trial"]["share"],
                looks=CONFIG["trial"]["looks"],
                runs=made(rng),
            ),
        ),
    )
