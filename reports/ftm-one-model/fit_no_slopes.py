"""The numbers of tutorial 21.4: a crowd of guesses in place of slopes, for a smooth
plume and for a simulator of torn gas that has no slopes. Writes
`fits/no_slopes.json`."""

import jax
import jax.numpy as jnp
import lineax as lx
import numpy as np
from balance import LEARN, MADE, SOURCE, Ground, Plumes, leaks, line, readings, spread
from fit_mask import CONFIG as MASK, station
from gaussx_infer import eki_step
from inversion import (
    BIN,
    CONFIG as PLUME,
    HOUR,
    STRAIGHT,
    best_fit,
    cells,
    first_guess,
    reader_of,
    real,
    waves,
)
from scipy.stats import norm
from sky import PARAMS, save, smooth_z
from winds import bar_of, fitted, learned, line_of

from geobench.tutorials.runs import rms
from geobench.tutorials.settings import read_settings


CONFIG = read_settings(__file__)
TORN = CONFIG["torn"]
WIND = MADE["shown"]["station"]["wind"]
FAR = norm.ppf(0.9)  # 8 of 10 lie within so many standard deviations


def nudge(members, runs, seen, steps, rng):
    """One of `steps` equal steps of a crowd towards a picture, without a slope.

    x ← x + C_xg (C_gg + α I)⁻¹ (y + √α e − g),  with α = `steps`

    Args:
        members: x, a guess in each row (member, unknown).
        runs: g, what the model makes of each guess, in units of the noise
            (member, number).
        seen: y, the same numbers of the picture.
    """
    told = seen + np.sqrt(steps) * rng.normal(size=runs.shape)
    even = lx.DiagonalLinearOperator(jnp.ones(len(seen)))
    return np.asarray(
        eki_step(members, runs, seen, even, dt=1 / steps, perturbed_obs=told)
    )


def rate_of(z):
    """kg/h, for the z of a smooth plume in the wind of the station."""
    return line_of(z) * WIND * HOUR


class Smooth:
    """The smooth plume of chapter 20 on the picture of the station, as a box that takes
    some z and returns numbers."""

    def __init__(self, ground, plumes):
        _, reading = station(ground, plumes)
        self.reader = reader_of(ground)
        picture = jnp.array(cells(reading))
        start = first_guess(reading, ground)
        z, self.own, bars = best_fit(self.reader, picture, start, STRAIGHT)
        self.z, self.bars = np.array(z[:PARAMS]), np.array(bars[:PARAMS, :PARAMS])
        self.weight = 1 / np.sqrt(np.array(self.reader.variance(self.own)).ravel())
        self.seen = np.array(waves(picture)).ravel() * self.weight
        self.picture = jax.jit(lambda z: self.reader.picture(real(smooth_z(z))))
        self.box = jax.jit(jax.vmap(lambda z: waves(self.picture(z)).ravel()))

    def __call__(self, members):
        return np.array(self.box(members)) * self.weight

    def fit(self, count, rng, steps=CONFIG["steps"]):
        """A crowd from before the picture to after it: a list with each step."""
        crowd = [rng.normal(size=(count, PARAMS))]
        for _ in range(steps):
            crowd.append(nudge(crowd[-1], self(crowd[-1]), self.seen, steps, rng))
        return crowd


def slopes(box, rng):
    """What a small crowd around the best fit says about the slope of a cell with the
    direction of the plume, beside the slope that JAX writes [ppm m per degree]."""
    rule, count = CONFIG["slopes"], CONFIG["shown"]["members"]
    size = BIN * MADE["size"]  # m
    middle = (
        rule["along"] * np.tan(PLUME["turn"] * box.z[1]) + PLUME["place"] * box.z[3]
    )
    column = int(SOURCE[1] / BIN + rule["along"] / size)
    crowd = box.z + rule["spread"] * rng.normal(size=(count, PARAMS))
    degrees = np.degrees(PLUME["turn"] * crowd[:, 1])
    runs = np.array(jax.vmap(box.picture)(jnp.array(crowd)))
    exact = jax.jacfwd(box.picture)(jnp.array(box.z))[..., 1]
    out = []
    for aside in rule["aside"]:
        row = int(SOURCE[0] / BIN + (middle + aside) / size)
        cell = runs[:, row, column]
        turn = degrees - degrees.mean()
        out.append(
            dict(
                turn=degrees.tolist(),
                reads=cell.tolist(),
                crowd=float(turn @ (cell - cell.mean()) / (turn @ turn)),
                slope=float(exact[row, column] / np.degrees(PLUME["turn"])),
                middle=[float(degrees.mean()), float(cell.mean())],
                best=[
                    float(np.degrees(PLUME["turn"] * box.z[1])),
                    float(box.picture(jnp.array(box.z))[row, column]),
                ],
            )
        )
    return out


def sizes(box):
    """How far a crowd ends from the fit with slopes, and how long its bar is beside
    that fit's, by the number of guesses."""
    out = []
    bar = bar_of(box.bars)
    for count in CONFIG["members"]:
        ends = [
            box.fit(count, np.random.default_rng([CONFIG["seed"], count, k]))[-1]
            for k in range(CONFIG["again"])
        ]
        rates = np.array([rate_of(e.mean(0)) for e in ends])
        bars = np.array([np.log(line_of(e)).std(ddof=1) for e in ends])
        out.append(
            dict(
                count=count,
                off=rms(np.log(rates / rate_of(box.z))),
                rates=np.quantile(rates, [0.1, 0.5, 0.9]).tolist(),
                bar=float(np.median(bars) / bar),
            )
        )
    return out


def sections(pictures, parts):
    """The gas downwind of the leak in some parts of the way, from pictures of cells
    (..., row, column): the sum in each part over its length."""
    rows, columns = np.indices(pictures.shape[-2:]) + 0.5
    across, along = rows * BIN - SOURCE[0], columns * BIN - SOURCE[1]
    way = np.hypot(across, along) * MADE["size"] / 1000  # km
    ahead = np.abs(np.degrees(np.arctan2(across, along))) < TORN["angle"]
    which = np.floor(way / TORN["until"] * parts)
    return np.stack(
        [pictures[..., ahead & (which == k)].sum(-1) * parts for k in range(parts)], -1
    )


def blocks(pictures, side):
    """The mean of blocks of cells, as a list."""
    rows, columns = (n // side for n in pictures.shape[-2:])
    some = pictures[..., : rows * side, : columns * side]
    some = some.reshape(*pictures.shape[:-2], rows, side, columns, side)
    return some.mean((-3, -1)).reshape(*pictures.shape[:-2], -1)


class Torn:
    """A simulator of torn gas as a box: a guess of Q / U goes in, and a picture with
    its own eddies and its own ground comes out. Here it takes its eddies from the 200
    plumes of chapter 19 that are there to learn from."""

    def __init__(self, ground, plumes):
        rates = leaks()
        pictures = [r for _, r in readings(plumes, ground, rates)]
        self.seen = np.array([cells(r) for r in pictures])
        self.true = rates / HOUR / plumes.wind  # kg/m, with the wind at 10 m
        guess = [line_of(first_guess(r, ground)[None])[0] for r in pictures]
        self.guess = np.array(guess)
        # ppm m for 1 kg/m
        gas = plumes.gas * plumes.wind[:, None, None] * HOUR
        self.gas = np.array([cells(g) for g in gas[LEARN]])
        rng = np.random.default_rng([CONFIG["seed"], 1])
        self.empty = np.array(
            [cells(ground.piece(rng, MADE["cells"])) for _ in range(TORN["draws"])]
        )
        self.read = ground.read

    def __call__(self, members, rng):
        gas = self.gas[rng.integers(len(self.gas), size=len(members))]
        ground = self.empty[rng.integers(len(self.empty), size=len(members))]
        return self.read(np.maximum(members, 0)[:, None, None] * gas) + ground

    def fit(self, number, count, listen, rng):
        """The crowd before and after a picture, in one step. The simulator puts all
        noise into its pictures, so that none is added here."""
        before = self.guess[number] * (1 + TORN["guess"] * rng.normal(size=count))
        runs = listen(self(before, rng))
        miss = listen(self.seen[number]) - runs
        x, g = before - before.mean(), runs - runs.mean(0)
        # the smallest gain that explains x by g, if there are more numbers than guesses
        gain = np.linalg.pinv(g, rcond=1e-8) @ x
        return before, before + miss @ gain


def judged(box, count, listen):
    """The torn plumes that nobody learned from: the estimate over the truth, the bar
    and how often it holds the truth."""
    ends = []
    for number in np.flatnonzero(~LEARN):
        rng = np.random.default_rng([CONFIG["seed"], 2, number])
        after = box.fit(number, count, listen, rng)[1]
        ends.append([after.mean(), after.std(ddof=1), box.true[number]])
    middle, bar, true = np.array(ends).T
    return spread(np.maximum(middle, 1e-3) / true) | dict(
        bar=float(np.median(bar / true)),
        holds=float(np.mean(np.abs(middle - true) < FAR * bar)),
    )


def smooth_scores(plumes):
    """The same scores for the smooth fits of chapter 20, with their own bars."""
    f, rates = fitted(), leaks()
    k, _ = learned(plumes.wind, rates)
    found = (line(k, plumes.wind) * line_of(f["z"]) * HOUR / rates)[~LEARN]
    bar = bar_of(f["bars"])[~LEARN]
    return spread(found) | dict(
        bar=float(np.median(bar)),
        holds=float(np.mean(np.abs(np.log(found)) < FAR * bar)),
    )


if __name__ == "__main__":
    ground = Ground()
    plumes = Plumes(ground.unit)
    smooth, torn = Smooth(ground, plumes), Torn(ground, plumes)
    shown, used = CONFIG["shown"], TORN["used"]
    crowd = smooth.fit(shown["members"], np.random.default_rng(shown["seed"]))
    cut = lambda parts: lambda p: sections(p, parts)
    block = lambda side: lambda p: blocks(p, side)
    listens = [cut(n) for n in TORN["cuts"]] + [block(s) for s in TORN["blocks"]]
    numbers = [int(np.size(f(torn.seen[0]))) for f in listens]

    first = spread((torn.guess / torn.true)[~LEARN])  # before any picture is used
    # the picture of the station, by the two boxes
    picture = station(ground, plumes)[1]
    torn.seen[0] = cells(picture)
    torn.guess[0] = line_of(first_guess(picture, ground)[None])[0]
    rng = np.random.default_rng(shown["seed"])
    before, after = torn.fit(0, TORN["members"][-1], cut(used), rng)
    save(
        "no_slopes",
        dict(
            rate=MASK["station"]["rate"],
            steps=CONFIG["steps"],
            slopes=slopes(smooth, np.random.default_rng(CONFIG["seed"])),
            best=dict(
                rate=float(rate_of(smooth.z)),
                turn=float(np.degrees(PLUME["turn"] * smooth.z[1])),
                bar=float(bar_of(smooth.bars)),
            ),
            crowd=[
                dict(
                    rate=rate_of(c).tolist(),
                    turn=np.degrees(PLUME["turn"] * c[:, 1]).tolist(),
                )
                for c in crowd
            ],
            sizes=sizes(smooth),
            smooth=smooth_scores(plumes),
            first=first,
            numbers=numbers,
            members=TORN["members"],
            torn=[[judged(torn, n, f) for f in listens] for n in TORN["members"]],
            station=dict(
                before=(before * WIND * HOUR).tolist(),
                after=(after * WIND * HOUR).tolist(),
            ),
        ),
    )
