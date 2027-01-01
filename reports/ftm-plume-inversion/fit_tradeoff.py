"""The numbers of 20.2: what a picture of a plume can tell apart, and what it can't."""

import jax
import jax.numpy as jnp
import lineax as lx
import numpy as np
from balance import LEARN, MADE, Ground, Plumes, leaks, line, spread
from fit_mask import CONFIG as MASK, station
from gaussx_infer import cramer_rao_bound, information_diagnostics
from inversion import (
    CONFIG as USUAL,
    HOUR,
    NAMES,
    STRAIGHT,
    best_fit,
    cells,
    first_guess,
    reader_of,
    real,
    save,
    waves,
)
from winds import CONFIG as WINDS, bar_of, fitted, learned, line_of

from geobench.tutorials.settings import read_settings


CONFIG = read_settings(__file__)


def split(reader, z, own):
    """What the picture says about the rate, the wind and the rest, one by one: their
    standard deviation before the picture, with it, and from the picture alone."""

    def predicted(z):
        return (
            waves(reader.picture(real(jnp.where(STRAIGHT, z, 0))))
            / jnp.sqrt(reader.variance(own))
        ).ravel()

    slopes = jax.jacfwd(predicted)(z)[:, : len(NAMES)]
    # one column for ln(Q / U) becomes two, for ln(Q) and ln(U)
    ratio = slopes[:, :1] / USUAL["rate"][1]
    slopes = jnp.concatenate([ratio, -ratio, slopes[:, 1:]], 1)
    before = jnp.array([USUAL["rate"][1], WINDS["error"], *np.ones(len(NAMES) - 1)])
    white = lx.DiagonalLinearOperator(jnp.ones(len(slopes)))
    alone = cramer_rao_bound(slopes, white)
    both = information_diagnostics(
        slopes,
        white,
        lx.TaggedLinearOperator(
            lx.DiagonalLinearOperator(before**2), lx.positive_semidefinite_tag
        ),
    )
    after = jnp.sqrt(jnp.diagonal(both.posterior_cov))
    deviation = after[:, None] * after
    return dict(
        names=["rate", "wind", *NAMES[1:]],
        before=before.tolist(),
        after=after.tolist(),
        alone=[float(v) if np.isfinite(v) else None for v in alone.std],
        alike=(both.posterior_cov / deviation).tolist(),
    )


def features():
    """What the best chain of each plume looks like."""
    f = fitted("bent")
    t = np.array(jax.vmap(real)(jnp.array(f["z"])))
    bends = t[:, len(NAMES) :]
    return np.column_stack(
        [
            np.ones(len(t)),
            t[:, 4],
            t[:, 5],
            np.log(np.sqrt((bends**2).mean(1)) + 0.01),
            np.log(f["own"] + 10),
            t[:, 0],
        ]
    )


def shape(plumes):
    """The wind guessed from the look of a plume alone: a straight line in what the fit
    found, learned on half of the plumes."""
    x, y = features(), np.log(plumes.wind)
    k = np.linalg.lstsq(x[LEARN], y[LEARN], rcond=None)[0]
    guess, test = x @ k, ~LEARN
    off = guess - y
    calm = plumes.strength < np.median(plumes.strength)
    own = float(off[test].std())
    return dict(
        true=plumes.wind[test].tolist(),
        guess=np.exp(guess[test]).tolist(),
        strong=(~calm[test]).astype(int).tolist(),
        nothing=float(y[test].std()),
        off=own,
        calm=spread(np.exp(off[test & calm])),
        rough=spread(np.exp(off[test & ~calm])),
        with_model=float(1 / np.hypot(1 / own, 1 / WINDS["error"])),
    )


def days(ground, plumes, reader, k, own):
    """How wrong the mean rate of some pictures of one leak is, for winds whose errors
    are a little or quite alike from day to day."""
    rate, wind = MASK["station"]["rate"], MADE["shown"]["station"]["wind"]
    rng = np.random.default_rng(WINDS["seed"])
    found = []
    for gas in plumes.shown["station"]:
        reading = ground.read(rate * gas) + ground.piece(rng, gas.shape)
        start = first_guess(reading, ground)
        z = best_fit(reader, jnp.array(cells(reading)), start, STRAIGHT)[0]
        found.append(line_of(z))
    lines, rule = np.log(np.array(found) * HOUR), CONFIG["days"]
    counts = np.arange(1, rule["most"] + 1)
    out = {}
    for shared in rule["shared"]:
        kicks = rng.normal(size=(rule["tries"], rule["most"]))
        same = rng.normal(size=(rule["tries"], 1))
        error = WINDS["error"] * (np.sqrt(1 - shared) * kicks + np.sqrt(shared) * same)
        some = rng.integers(len(lines), size=kicks.shape)
        each = lines[some] + np.log(line(k, wind * np.exp(error)))
        mean = each.cumsum(1) / counts
        out[str(shared)] = np.sqrt(((mean - np.log(rate)) ** 2).mean(0)).tolist()
    return dict(
        counts=counts.tolist(),
        of=out,
        rates=(np.exp(lines) * line(k, wind)).tolist(),
        rule={
            str(s): np.sqrt(
                own**2 / counts + WINDS["error"] ** 2 * ((1 - s) / counts + s)
            ).tolist()
            for s in rule["shared"]
        },
    )


if __name__ == "__main__":
    ground = Ground()
    plumes, reader = Plumes(ground.unit), reader_of(ground)
    k, own = learned(plumes.wind, leaks())
    _, reading = station(ground, plumes)
    picture, start = jnp.array(cells(reading)), first_guess(reading, ground)
    z, error, bars = best_fit(reader, picture, start, STRAIGHT)
    wind = MADE["shown"]["station"]["wind"]
    save(
        "tradeoff",
        dict(
            rate=MASK["station"]["rate"],
            wind=wind,
            told=WINDS["error"],
            line=float(line_of(z)) * HOUR,
            bar=float(bar_of(bars)),
            effective=k.tolist(),
            own=own,
            split=split(reader, z, error),
            shape=shape(plumes),
            days=days(ground, plumes, reader, k, own),
        ),
    )
