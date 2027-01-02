"""Tutorial 27.7: a site is on our list because it leaked. What that does to the share of
its time on, in made sites, at the gas site and in the Permian."""

import jax
import jax.numpy as jnp
import numpy as np
from looks import all_looks
from plumax.population import log_prob_given_detected, log_prob_given_discovery
from pyrox_xtreme.point_processes.operators import OnOffRateSource
from site_record import TAILS, load, save

from geobench.tutorials.settings import read_settings


jax.config.update("jax_enable_x64", True)
CONFIG = read_settings(__file__)


def four_counts(seen):
    """The share of the looks with a leak at the sites seen at least once: over all looks,
    without the one that found each site, and over those that came after it."""
    its = seen[seen.any(1)]
    looks = its.shape[1]
    first = its.argmax(1)
    later = looks - 1 - first
    hits = its.sum(1)
    return dict(
        sites=len(its),
        all=hits.mean() / looks,
        without=(hits - 1).mean() / (looks - 1),
        after=(hits - 1).sum() / later.sum(),
    )


def made(rng):
    """Equal sites and mixed ones, with a perfect camera."""
    n, m, p = CONFIG["sites"], CONFIG["looks"], CONFIG["share"]
    equal = four_counts(rng.random((n, m)) < p)
    own = rng.beta(*CONFIG["mixed"], n)
    seen = rng.random((n, m)) < own[:, None]
    found = seen.any(1)
    counts = np.array(CONFIG["counts"])
    return dict(
        equal=equal,
        # the chance that a look sees a leak, given that one of them did
        curve=dict(looks=counts, all=p / (1 - (1 - p) ** counts)),
        field=CONFIG["share"],
        mixed=dict(
            four_counts(seen),
            listed=own[found].mean(),
            missed=own[~found].mean(),
            few=np.quantile(own[found], [0.1, 0.5, 0.9]),
        ),
    )


def with_plumax(rng):
    """The best share by plumax, if the record is taken as it is, given the look that
    found the site, and given that there is a find in it."""
    c, m = CONFIG["likelihood"], CONFIG["looks"]
    seen = rng.random((c["sites"], m)) < CONFIG["share"]
    seen = seen[seen.any(1)]
    times = jnp.arange(m, dtype=float)
    shares = np.linspace(*c["shares"][:2], int(c["shares"][2]))
    rows, count = np.unique(seen, axis=0, return_counts=True)
    hit = jnp.asarray(rows)
    first = hit.argmax(1)
    # a perfect camera sees a leak if and only if the site is on: (looks, [off, on])
    probs = jnp.stack([~hit, hit], -1).astype(float)
    never = jnp.broadcast_to(jnp.array([1.0, 0.0]), (m, 2))
    one = jnp.ones(m, bool)

    def each(share):
        source = OnOffRateSource(
            c["fast"] * share, c["fast"] * (1 - share), jnp.ones(1), jnp.ones(1)
        )
        after = lambda e, d: log_prob_given_discovery(
            source,
            times,
            jnp.where((jnp.arange(m) >= d)[:, None], e, 1.0),
            jnp.arange(m) >= d,
            discovery_index=d,
        )
        return (
            jax.vmap(lambda e: source.log_prob(times, e, one))(probs),
            jax.vmap(after)(probs, first),
            jax.vmap(
                lambda e, d: log_prob_given_discovery(
                    source, times, e, one, discovery_index=d
                )
            )(probs, first),
            jax.vmap(lambda e: log_prob_given_detected(source, times, e, never, one))(
                probs
            ),
        )

    logs = [np.asarray(x) @ count for x in jax.vmap(each)(jnp.asarray(shares))]
    names = ("as_it_is", "after_discovery", "before_too", "given_a_find")
    return dict(
        sites=len(seen),
        **{k: shares[v.argmax()] for k, v in zip(names, logs, strict=True)},
    )


def gas_site():
    """Ten looks a day apart at the real record, from every minute at which they could
    begin, and how often the site is on at some time after a look that saw it on."""
    c, on = CONFIG["gas_site"], load()["on"]
    gap = round(c["gap"] * 60)
    start = np.arange(len(on) - gap * (CONFIG["looks"] - 1))
    seen = on[start[:, None] + gap * np.arange(CONFIG["looks"])]
    lags = [round(h * 60) for h in c["lags"]]
    return dict(
        share=on.mean(),
        **four_counts(seen),
        again=[
            dict(hours=h, share=(on[:-d] & on[d:]).sum() / on[:-d].sum())
            for h, d in zip(c["lags"], lags, strict=True)
        ],
    )


def permian(rng):
    """The list as it stood after some days of flights: what it said about its own sources,
    and what the plane saw there on the later days."""
    table = all_looks()
    day = np.floor(table.days.to_numpy()).astype(int)
    flown = np.unique(day)
    source, seen = table.source.to_numpy(), table.seen.to_numpy()
    count = source.max() + 1
    found = np.full(count, np.inf)
    np.minimum.at(found, source[seen], table.days.to_numpy()[seen])
    since = table.days.to_numpy() - found[source]
    sums = lambda which: np.array(
        [
            np.bincount(source[which], seen[which], count),
            np.bincount(source[which], minlength=count),
        ]
    )

    def share(which):
        """Hits over looks, and its range if other sources had been flown over."""
        k, n = sums(which)
        draw = rng.integers(count, size=(CONFIG["draws"], count))
        ends = np.quantile(k[draw].sum(1) / n[draw].sum(1), TAILS)
        return dict(share=k.sum() / n.sum(), ends=ends, looks=n.sum())

    cuts = []
    for cut in CONFIG["permian"]["cuts"]:
        last = flown[cut - 1]
        listed = found[source] < last + 1
        before = day <= last
        cuts.append(
            dict(
                days=cut,
                sources=int((found < last + 1).sum()),
                all=share(listed & before),
                after=share(listed & before & (since > 0)),
                other_day=share(listed & before & (day > np.floor(found[source]))),
                truth=share(listed & ~before),
            )
        )
    edges = CONFIG["permian"]["lags"]
    lags = [
        dict(low=a, high=b, **share((since > a) & (since <= b)))
        for a, b in zip(edges[:-1], edges[1:], strict=True)
    ]
    return dict(
        days=len(flown),
        sources=count,
        whole=share(np.ones(len(seen), bool)),
        after=share(since > 0),
        cuts=cuts,
        lags=lags,
    )


if __name__ == "__main__":
    rng = np.random.default_rng(CONFIG["seed"])
    save(
        "found",
        dict(
            made=made(rng),
            plumax=with_plumax(rng),
            gas_site=gas_site(),
            permian=permian(rng),
        ),
    )
