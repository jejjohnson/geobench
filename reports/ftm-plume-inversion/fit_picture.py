"""The numbers of 20.1: a chain of puffs moved until it looks like the picture."""

import jax
import jax.numpy as jnp
import numpy as np
from balance import (
    LEARN,
    MADE,
    SOURCE,
    Ground,
    Plumes,
    calibrate,
    leaks,
    line,
    spread,
    winds_that_fit,
)
from fit_mask import CONFIG as MASK, station
from inversion import (
    BENT,
    CONFIG as USUAL,
    HOUR,
    NAMES,
    PIXELS,
    STRAIGHT,
    best_fit,
    cells,
    first_guess,
    fit,
    puffs,
    reader_of,
    real,
    save,
    start_at,
)
from winds import bar_of, fitted, line_of

from geobench.tutorials.runs import rms
from geobench.tutorials.settings import read_settings


CONFIG = read_settings(__file__)
WIND = MADE["shown"]["station"]["wind"]


def told(z):
    """The parameters of a fit in words that a page can use."""
    t = np.array(real(z))
    return dict(
        line=float(np.exp(t[0])),
        rate=float(np.exp(t[0]) * WIND * HOUR),
        turn=float(np.degrees(t[1])),
        place=t[2:4].tolist(),
        width=float(np.exp(t[4])),
        growth=float(t[5]),
        bends=t[len(NAMES) :].tolist(),
    )


def shown(reader, reading, z, own, bars):
    """A fit beside the picture, pixel by pixel in the rows that the page shows."""
    rows = slice(*MASK["station"]["rows"])
    model = np.array(reader.picture(real(z), PIXELS))[rows]
    x, y, _ = puffs(real(z))
    return told(z) | dict(
        own=float(own),
        picture=model.tolist(),
        left=rms(reading[rows] - model),
        path=[x.tolist(), y.tolist()],
        bar=float(bar_of(bars)),
        turn_bar=float(np.degrees(USUAL["turn"] * np.sqrt(bars[1, 1]))),
    )


def starts(reader, picture, line):
    """Where a fit ends for each direction that it starts from."""
    at = np.arange(-180, 180, CONFIG["every"])
    first = jnp.array([start_at(line, np.radians(turn)) for turn in at])
    z, own, _, cost = jax.vmap(fit, (None, None, 0, None))(
        reader, picture, first, STRAIGHT
    )
    return [
        dict(at=float(a), cost=float(c), own=float(o)) | told(one)
        for a, c, o, one in zip(at, cost, own, z, strict=True)
    ]


def scores(ground, plumes, rates):
    """The leak over the truth on the plumes that didn't fit the wind: two chains, and
    the longest way of chapter 19, each with an effective wind of its own."""
    found = winds_that_fit(plumes, ground, rates)
    effective = {"mass": found["longest"][:, 0]}
    fits = {n: fitted(n) for n in ("straight", "bent")}
    effective |= {n: rates / HOUR / line_of(f["z"]) for n, f in fits.items()}
    low, high = CONFIG["sizes"]
    groups = [rates < low, (rates >= low) & (rates < high), rates >= high]
    out = {}
    for n, wind in effective.items():
        k = calibrate(plumes.wind[LEARN], wind[LEARN])
        ratio = line(k, plumes.wind) / wind
        out[n] = dict(
            wind=k.tolist(),
            plain=spread((plumes.wind / wind)[~LEARN]),
            all=spread(ratio[~LEARN]),
            sizes=[spread(ratio[g & ~LEARN]) for g in groups],
        )
        if n in fits:
            own, bar = fits[n]["own"], bar_of(fits[n]["bars"])
            out[n] |= dict(own=float(np.median(own)), bar=float(np.median(bar)))
    return out


def rule(reader, ground):
    """What a page needs to draw the chain of some parameters itself."""
    return dict(
        size=MADE["size"],
        unit=ground.unit,
        gas=reader.gas.tolist(),
        reads=reader.reads.tolist(),
        **{n: USUAL["puffs"][n] for n in ("count", "every", "start")},
    )


if __name__ == "__main__":
    ground = Ground()
    plumes, reader = Plumes(ground.unit), reader_of(ground)
    gas, reading = station(ground, plumes)
    picture, start = jnp.array(cells(reading)), first_guess(reading, ground)
    straight = best_fit(reader, picture, start, STRAIGHT)
    bent = fit(reader, picture, straight[0], BENT)[:3]
    rows = slice(*MASK["station"]["rows"])
    save(
        "picture",
        dict(
            rate=MASK["station"]["rate"],
            wind=WIND,
            noise=ground.noise,
            cell=float(jnp.sqrt(reader.ground.mean())),
            reading=reading[rows].tolist(),
            rule=rule(reader, ground),
            source=[SOURCE[0] - rows.start, SOURCE[1]],
            guess=told(start),
            straight=shown(reader, reading, *straight),
            bent=shown(reader, reading, *bent),
            starts=starts(reader, picture, told(start)["line"]),
            scores=scores(ground, plumes, leaks()),
        ),
    )
