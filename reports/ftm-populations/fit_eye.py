"""What the camera sees and how it misreads, from two looks at one leak some minutes apart."""

import jax
import jax.numpy as jnp
import fit_pairs as by_reading  # of xev-permian-looks
import numpy as np
from drawing_lots import posterior
from jax.scipy.stats import norm
from looks import all_looks
from machine import NODES, REFERENCE, WEIGHTS, between, chance, save

from geobench.tutorials.settings import read_settings


CONFIG = read_settings(__file__)


def log_pairs(q, pairs):
    """Two looks at one leak, given that at least one of them saw it. Whether a look sees the
    leak depends on the leak itself, and the two readings miss it each on its own."""
    sizes = q["mu"] + jnp.exp(q["spread"]) * jnp.asarray(NODES)
    misread = jnp.exp(q["misread"])

    def look(x, wind):
        known = jnp.isfinite(x)[:, None]
        reading = norm.pdf(jnp.nan_to_num(x)[:, None], sizes, misread)
        return chance(q, sizes, wind[:, None]), jnp.where(known, reading, 1.0)

    first, read = look(pairs.first, pairs.wind)
    second, read_too = look(pairs.second, pairs.wind_too)
    too = jnp.where(pairs.too[:, None], second * read_too, 1 - second)
    weights = jnp.asarray(WEIGHTS)
    both = (first * read * too) @ weights
    at_least_once = (1 - (1 - first) * (1 - second)) @ weights
    return (jnp.log(both) - jnp.log(at_least_once)).sum()


def prior(q, priors):
    return sum(norm.logpdf(q[k], *v) for k, v in priors.items())


if __name__ == "__main__":
    jax.config.update("jax_enable_x64", True)
    rng = np.random.default_rng(CONFIG["seed"])
    table = all_looks()
    pairs, used = by_reading.pair_table(table)
    used = jax.tree.map(jnp.asarray, used)
    priors = CONFIG["priors"]
    draws, best, worth = posterior(
        lambda q: log_pairs(q, used) + prior(q, priors),
        {k: jnp.asarray(float(v[0])) for k, v in priors.items()},
        rng,
    )
    _, rival, _ = posterior(
        lambda q: by_reading.pairs_logp(q, used), by_reading.START, rng
    )
    old = by_reading.CONFIG["priors"]
    low, high, points = CONFIG["rates"]
    rates = np.geomspace(low, high, int(points))
    eyes = {k: jnp.asarray(v)[:, None, None] for k, v in draws.items()}
    winds = jnp.log(jnp.asarray(CONFIG["winds"]) / REFERENCE)[:, None]
    curves = between(np.asarray(chance(eyes, jnp.log(rates), winds)))
    a = pairs[
        pairs.seen & pairs.seen_next & pairs.rate.notna() & pairs.rate_next.notna()
    ]
    save(
        "eye",
        dict(
            pairs=len(pairs),
            used=len(used.first),
            both=int((pairs.seen & pairs.seen_next).sum()),
            one=int((pairs.seen != pairs.seen_next).sum()),
            twice=dict(first=a.rate, second=a.rate_next),
            winds=CONFIG["winds"],
            rates=rates,
            curves=curves.transpose(1, 0, 2),
            half=between(np.exp(draws["half"])),
            power=between(draws["power"]),
            ceiling=between(1 / (1 + np.exp(-draws["ceiling"]))),
            misread=between(np.exp(np.exp(draws["misread"]))),
            best={k: float(v) for k, v in best.items()},
            worth=worth,
            nats=dict(
                by_leak=float(log_pairs(best, used)),
                by_reading=float(
                    by_reading.pairs_logp(rival, used) - prior(rival, old)
                ),
            ),
            draws={
                k: v[: CONFIG["kept"]]
                for k, v in draws.items()
                if k not in ("mu", "spread")
            },
        ),
    )
