"""What the camera sees and how it misreads, from two looks at one leak some minutes apart."""

import fit_pairs as by_reading  # of xev-permian-looks
import jax
import jax.numpy as jnp
import numpy as np
from drawing_lots import posterior
from jax.scipy.stats import norm
from looks import all_looks
from machine import NODES, REFERENCE, WEIGHTS, between, chance, log_prior, save
from plumes import windy_flights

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


def fit(pairs, rng):
    """Draws of the eye and of the law of these leaks, the best one, and what they're worth."""
    pairs = jax.tree.map(jnp.asarray, pairs)
    priors = CONFIG["priors"]
    start = {k: jnp.asarray(float(v[0])) for k, v in priors.items()}
    return posterior(lambda q: log_pairs(q, pairs) + log_prior(q, priors), start, rng)


def of_the_eye(draws):
    """The first draws, without the law of the leaks in the pairs."""
    return {
        k: v[: CONFIG["kept"]] for k, v in draws.items() if k not in ("mu", "spread")
    }


def blind_to(pairs, used, rng):
    """Eyes that haven't seen what a test will hide: the windy strips, or one flight."""
    _, strips = windy_flights()
    numbers = strips.drop_duplicates("flight").set_index("flight").flight_id
    mine = pairs[pairs.seen | pairs.seen_next]  # the rows of `used`
    flight = mine.scene.str[:11].map(numbers).to_numpy()
    calm = (mine[["wind", "wind_next"]] < CONFIG["calm"]).all(axis=1).to_numpy()
    keep = {"windy": calm} | {str(f): flight != f for f in numbers}
    return {k: of_the_eye(patient(used, m, rng)) for k, m in keep.items()}


def patient(used, mine, rng):
    """Draws from some of the pairs. Now and then one far point gets most of the weight, and
    `posterior` refuses: then the points are drawn again."""
    some = jax.tree.map(lambda v: v[mine], used)
    for _ in range(CONFIG["tries"] - 1):
        try:
            return fit(some, rng)[0]
        except ValueError as error:
            print("drawn again:", error)
    return fit(some, rng)[0]


if __name__ == "__main__":
    jax.config.update("jax_enable_x64", True)
    rng = np.random.default_rng(CONFIG["seed"])
    table = all_looks()
    pairs, used = by_reading.pair_table(table)
    without = blind_to(pairs, used, np.random.default_rng(CONFIG["seed"] + 1))
    draws, best, worth = fit(used, rng)
    used = jax.tree.map(jnp.asarray, used)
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
                    by_reading.pairs_logp(rival, used) - log_prior(rival, old)
                ),
            ),
            draws=of_the_eye(draws),
            without=without,
        ),
    )
