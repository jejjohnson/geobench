"""Tutorial 28.3: the worse the camera, the bigger the average plume. The wind shows it on
one camera, the law on all of them, and then we try to go back."""

import jax
import jax.numpy as jnp
import numpy as np
from fit_repair import CONFIG as REPAIR
from fit_thinned import CONFIG as THINNED
from grids import cells, draw, log_seen, log_sizes
from machine import (
    REFERENCE,
    between,
    eyes,
    flights,
    laser,
    laws,
    log_prior,
    save,
    share,
)
from scipy.special import expit
from scipy.stats import norm

from geobench.tutorials.settings import read_settings


CONFIG = read_settings(__file__)
GRID = cells("wide")
Z = np.linspace(*np.log(CONFIG["sizes"][:2]), int(CONFIG["sizes"][2]))


def by_wind(record, law, eye, rng):
    """Pace and average reading in each group of winds: what came, its range if the strips
    are drawn again, and what the one law expects."""
    wind = np.exp(record.wind) * REFERENCE
    edges = np.array(CONFIG["winds"])
    group = np.digitize(wind, edges) - 1
    size = np.exp(record.logs)
    rated = np.isfinite(size)
    strips = len(wind)
    n = np.bincount(record.strip, minlength=strips)
    with_rate = np.bincount(record.strip[rated], minlength=strips)
    total = np.bincount(record.strip[rated], size[rated], minlength=strips)
    mu, sigma = (jnp.asarray(v)[:, None] for v in (law["mu"], np.exp(law["spread"])))
    mine = {k: v[:, None] for k, v in eye.items()}
    sees = np.asarray(share(mine, mu, sigma, record.wind))
    # the mean reading among the plumes that are seen: a law moved up by σ²
    misread = jnp.exp(mine["misread"])
    heavy = np.asarray(share(mine, mu + sigma**2, sigma, record.wind))
    mean = np.asarray(jnp.exp(mu + sigma**2 / 2 + misread**2 / 2))
    out = []
    for k in range(len(edges) - 1):
        here = np.flatnonzero(group == k)
        again = rng.choice(here, size=(CONFIG["redrawn"], len(here)))
        t = record.hours[here]
        out.append(
            dict(
                wind=[edges[k], edges[k + 1]],
                middle=np.median(wind[here]),
                strips=len(here),
                flights=len(np.unique(record.flight[here])),
                hours=t.sum(),
                plumes=n[here].sum(),
                pace=n[here].sum() / t.sum(),
                pace_range=between(n[again].sum(1) / record.hours[again].sum(1)),
                mean=total[here].sum() / with_rate[here].sum(),
                mean_range=between(total[again].sum(1) / with_rate[again].sum(1)),
                law_pace=between(law["pace"] * (sees[:, here] @ t) / t.sum()),
                law_mean=between(
                    mean[:, 0] * (heavy[:, here] @ t) / (sees[:, here] @ t)
                ),
                share=between((sees[:, here] @ t) / t.sum()),
                gas=between((heavy[:, here] @ t) / t.sum()),
            )
        )
    return out


def through(rate, f, half, slope):
    """What a camera reports of leaks of these rates, of which there is a part `f` each: the
    share of the leaks and of the gas that it sees, and the average of what it sees."""
    sees = f * expit(slope * np.log(rate / half))
    return dict(
        leaks=sees.sum(),
        gas=(sees * rate).sum() / (f * rate).sum(),
        mean=(sees * rate).sum() / sees.sum(),
    )


def one_side(record, eye, key):
    """The law from some of the strips alone, over some draws of the eye."""
    rated = np.isfinite(record.logs)
    logs, wind = (
        jnp.asarray(v) for v in (record.logs[rated], record.wind[record.strip[rated]])
    )
    prior = log_prior(GRID._asdict(), REPAIR["priors"])

    windy, count = (
        jnp.asarray(v, float) for v in np.unique(np.asarray(wind), return_counts=True)
    )

    def one(args):
        eye, key = args
        fit = log_sizes(GRID, eye, logs, wind, jnp.ones(len(logs), bool)) + prior
        # given that they were seen: each plume over the share that is seen in its wind
        return draw(GRID, key, fit - log_seen(GRID, eye, windy, count), CONFIG["kept"])[
            :2
        ]

    some = {k: v[: CONFIG["eyes"]] for k, v in eye.items()}
    m, s = jax.lax.map(
        one, (some, jax.random.split(key, CONFIG["eyes"])), batch_size=10
    )
    m, s = np.asarray(m).ravel(), np.exp(np.asarray(s).ravel())
    return dict(
        plumes=len(logs),
        reading=np.exp(record.logs[rated]).mean(),
        median=between(np.exp(m)),
        mean=between(np.exp(m + s**2 / 2)),
    )


if __name__ == "__main__":
    jax.config.update("jax_enable_x64", True)
    rng = np.random.default_rng(CONFIG["seed"])
    k1, k3, k4 = jax.random.split(jax.random.key(CONFIG["seed"]), 3)
    record, eye = flights(), eyes()
    law = laws(eye, record, k1)
    mu, sigma = np.median(law["mu"]), np.median(np.exp(law["spread"]))
    f = norm.pdf(Z, mu, sigma)
    found = laser()
    basins = dict(
        ours=(np.exp(Z), f / f.sum()),
        laser=(found, np.full(len(found), 1 / len(found))),
    )
    low, high, n = CONFIG["halves"]
    halves = np.geomspace(low, high, int(n))
    out = dict(
        by_wind=by_wind(record, law, eye, rng),
        halves=halves,
        laws={},
    )
    for name, (rate, part) in basins.items():
        curve = [through(rate, part, h, CONFIG["slope"]) for h in halves]
        out["laws"][name] = dict(
            true=(rate * part).sum(),
            curve={k: [c[k] for c in curve] for k in curve[0]},
            instruments={
                k: dict(through(rate, part, **i), half=i["half"])
                for k, i in CONFIG["instruments"].items()
            },
        )
    calm = np.exp(record.wind) * REFERENCE < THINNED["calm"]
    out["sides"] = dict(
        calm=one_side(record.only(calm), eye, k3),
        windy=one_side(record.only(~calm), eye, k4),
    )
    save("missing", out)
    r = lambda v: np.round(np.asarray(v, float), 2).tolist()
    for b in out["by_wind"]:
        print({k: r(v) for k, v in b.items()})
    for n_, v in out["laws"].items():
        print(
            n_,
            r(v["true"]),
            {k: {a: r(b) for a, b in i.items()} for k, i in v["instruments"].items()},
        )
    print({k: {a: r(b) for a, b in v.items()} for k, v in out["sides"].items()})
