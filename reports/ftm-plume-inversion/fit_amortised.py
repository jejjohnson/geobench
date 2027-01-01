"""The numbers of 20.5: a network that answers at once, beside the fit and the sampler."""

import json

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
from balance import LEARN, MADE, SOURCE, Ground, Plumes, leaks, line, readings
from fit_mask import CONFIG as MASK, station
from fit_networks import CONFIG as NETS
from fit_sample import CONFIG as SAMPLE, draws, first, window
from inversion import (
    HERE,
    HOUR,
    REPORTS,
    STRAIGHT,
    best_fit,
    cells,
    first_guess,
    reader_of,
    save,
)
from network import even, restore
from sampling import CONFIG as SAMPLING, begin, sampler
from scipy.special import ndtr, ndtri
from winds import CONFIG as WINDS, bar_of, fitted, learned, line_of, told_winds

from geobench.tutorials.runs import median_seconds
from geobench.tutorials.settings import read_settings


CONFIG = read_settings(__file__)
KINDS = ("ragged", "even")
WIND = MADE["shown"]["station"]["wind"]


@eqx.filter_jit
def answers(net, pictures, told):
    """The bell curves of many pictures."""
    return jax.vmap(net)(pictures.astype("float32"), told.astype("float32"))


def drawn(net, pictures, told, rng):
    """Draws of ln Q [kg/h] and of ln U for each picture."""
    share, middle, log_width = map(
        np.array, answers(net, jnp.array(pictures), jnp.array(told))
    )
    pick = (rng.random((len(told), CONFIG["draws"], 1)) > share.cumsum(1)[:, None]).sum(
        -1
    )
    pick = np.minimum(pick, share.shape[1] - 1)
    take = lambda v: np.take_along_axis(v, pick[..., None], 1)
    y = take(middle) + np.exp(take(log_width)) * rng.normal(size=(*pick.shape, 2))
    wind = y[..., 1] + np.log(told)[:, None]
    return y[..., 0] + wind + np.log(HOUR), wind


def score(found, true):
    """How far off and how honest some draws of ln Q are: one row for each picture."""
    middle = np.median(found, 1)
    off = middle - true
    low, high = (
        np.quantile(found, [0.5 + s * level / 2 for level in CONFIG["levels"]], 1)
        for s in (-1, 1)
    )
    ranks = (found < true[:, None]).mean(1)
    return dict(
        off=float(np.sqrt((off**2).mean())),
        level=float(np.exp(off.mean())),
        bar=float(np.median(np.diff(np.quantile(found, [0.16, 0.84], 1), axis=0) / 2)),
        held=((low < true) & (true < high)).mean(1).tolist(),
        ranks=np.histogram(ranks, CONFIG["bins"], (0, 1))[0].tolist(),
        middle=np.exp(middle).tolist(),
    )


def by_fit(plumes, rates, told, rng):
    """The same from the fits of 20.1 with the bars of 20.3, and with the bar of the
    picture and the wind alone."""
    f, (k, own) = fitted(), learned(plumes.wind, rates)
    middle = np.log(line_of(f["z"]) * HOUR * line(k, told))[~LEARN]
    slope = k[0] * told / line(k, told) * WINDS["error"]
    short = np.hypot(bar_of(f["bars"]), slope)[~LEARN]
    kicks = rng.normal(size=(len(middle), CONFIG["draws"]))
    draw = lambda bar: middle[:, None] + bar[:, None] * kicks
    return draw(np.hypot(short, own)), draw(short), k, own


def by_fit_in(plumes, rates, told, rng):
    """The fits again, for somebody who also knows which winds are possible, as the
    networks do: those of the simulation, each octave as likely."""
    f, (k, own) = fitted(), learned(plumes.wind, rates)
    wind, bar = np.log(told[~LEARN])[:, None], np.hypot(bar_of(f["bars"]), own)[~LEARN]
    ends = (np.log(MADE["worlds"]["wind"]) - wind) / WINDS["error"]
    low, high = ndtr(ends).T[..., None]
    chance = low + (high - low) * rng.random((len(wind), CONFIG["draws"]))
    wind = np.exp(wind + WINDS["error"] * ndtri(chance))
    lines = np.log(line_of(f["z"])[~LEARN] * HOUR)[:, None] + np.log(line(k, wind))
    return lines + bar[:, None] * rng.normal(size=wind.shape), np.log(wind)


def turned(plumes, ground, rates):
    """The test pictures again, with their ground the other way round. The networks have
    seen pieces of the same desert, but never mirrored along the wind."""
    out = []
    for i, (gas, reading) in enumerate(readings(plumes, ground, rates)):
        if not LEARN[i]:
            read = ground.read(gas)
            out.append(cells(read + (reading - read)[:, ::-1]))
    return np.array(out)


def published(ground, nets, rng):
    """What the networks say of the published plumes that lie alone."""
    plumes = json.loads((REPORTS / "ftm-mass-balance/fits/published.json").read_text())
    some = [p for p in plumes if p["name"] in SAMPLE["real"]]
    pictures = np.array([cells(window(ground, p)) for p in some])
    told = np.array([p["wind"] for p in some])
    found, winds = {}, {}
    for n, net in nets.items():
        leak, wind = np.exp(drawn(net, pictures, told, rng))
        found[n], winds[n] = leak, np.median(wind, 1).tolist()
    return [
        {n: p[n] for n in ("name", "rate", "spread", "wind")}
        | {n: np.quantile(q[i], [0.1, 0.5, 0.9]).tolist() for n, q in found.items()}
        | dict(winds={n: w[i] for n, w in winds.items()})
        for i, p in enumerate(some)
    ]


def strangers(ground, reader, nets, rng):
    """Plumes that are smooth where the networks with ragged ones have only seen torn
    ones: even plumes with a known leak, and the drawings that 20.3 made of the published
    plumes, each on pieces of clean ground."""
    pieces = [cells(ground.piece(rng, MADE["cells"])) for _ in range(CONFIG["pieces"])]
    gas, wind = even(rng, CONFIG["smooth"])
    rate = np.exp(rng.uniform(*np.log(CONFIG["rates"]), len(wind)))
    gas = np.interp(
        gas * (rate / HOUR / ground.unit)[:, None, None], reader.gas, reader.reads
    )
    picture = gas + np.resize(pieces, gas.shape)
    off = {
        n: np.median(drawn(net, picture, wind, rng)[0], 1) - np.log(rate)
        for n, net in nets.items()
    }
    ends = lambda v: np.exp(np.quantile(v, [0.1, 0.5, 0.9])).tolist()
    fits = json.loads((HERE / "fits/sample.json").read_text())["published"]
    return dict(
        smooth={n: ends(v) for n, v in off.items()},
        drawings=[
            dict(name=p["name"], fit=p["half"])
            | {
                n: float(np.median(np.exp(drawn(net, *seen(p, pieces), rng)[0])))
                for n, net in nets.items()
            }
            for p in fits
        ],
    )


def stopped(plumes, ground, nets, rng):
    """The ragged test plumes with a leak of one rate, whole and with all gas gone
    beyond some way from the leak, as if it had just begun: the estimate over the truth,
    and the least share of its gas that a whole plume has beyond the first kilometre."""
    rule, test = CONFIG["stopped"], np.flatnonzero(~LEARN)
    at = lambda way: SOURCE[1] + round(way / MADE["size"])
    gas = [a for a, _ in readings(plumes, ground, np.full(len(LEARN), rule["rate"]))]
    gas = np.array([gas[i] for i in test])
    short = np.where(np.arange(gas.shape[-1]) < at(rule["way"]), gas, 0.0)
    far = gas[..., at(1000.0) :].sum((1, 2)) / gas[..., SOURCE[1] :].sum((1, 2))
    out = dict(far=float(far.min()))
    for name, some in (("whole", gas), ("short", short)):
        pictures = [cells(ground.read(a) + ground.piece(rng, a.shape)) for a in some]
        out[name] = {
            n: np.exp(
                np.quantile(
                    np.median(
                        drawn(net, np.array(pictures), plumes.wind[test], rng)[0], 1
                    )
                    - np.log(rule["rate"]),
                    [0.1, 0.5, 0.9],
                )
            ).tolist()
            for n, net in nets.items()
        }
    return out


def seen(p, pieces):
    """The drawing of a published plume on pieces of clean ground, and its wind."""
    return np.array(p["model"]) + np.array(pieces), np.full(len(pieces), p["wind"])


def leans(net, pictures, plumes, rates, rng):
    """What the network says when everybody is told too much or too little wind by the
    same factor, and for worlds with weak and with strong eddies."""
    test, out = ~LEARN, []
    true, wind = np.log(rates[test]), plumes.wind[test]
    for factor in CONFIG["told"]:
        leak, guess = drawn(net, pictures[test], factor * wind, rng)
        off = np.median(leak, 1) - true
        weak = plumes.strength[test] < np.median(plumes.strength)
        out.append(
            dict(
                factor=factor,
                leak=float(np.exp(np.median(off))),
                wind=float(np.exp(np.median(np.median(guess, 1) - np.log(wind)))),
                weak=float(np.exp(np.median(off[weak]))),
                strong=float(np.exp(np.median(off[~weak]))),
            )
        )
    return out


def beyond(ground, plumes, net, rng):
    """Leaks of the station that are larger than any the network has learned from."""
    gas, out = plumes.shown["station"], []
    for rate in CONFIG["beyond"]:
        pictures = [
            cells(ground.read(rate * g) + ground.piece(rng, g.shape)) for g in gas
        ]
        told = WIND * np.exp(WINDS["error"] * rng.normal(size=len(gas)))
        found = np.exp(drawn(net, np.array(pictures), told, rng)[0])
        ends = np.quantile(found, [0.1, 0.9], 1)
        out.append(
            dict(
                rate=rate,
                ratio=np.quantile(np.median(found, 1) / rate, [0.1, 0.5, 0.9]).tolist(),
                held=float(((ends[0] < rate) & (rate < ends[1])).mean()),
            )
        )
    return out


if __name__ == "__main__":
    ground = Ground()
    plumes, reader, rates = Plumes(ground.unit), reader_of(ground), leaks()
    rng, told = np.random.default_rng(CONFIG["seed"]), told_winds(plumes.wind)
    pictures = np.array([cells(r) for _, r in readings(plumes, ground, rates)])
    true, test = np.log(rates[~LEARN]), ~LEARN
    nets = {f"{n}_{s}": restore(f"{n}_{s}") for n in KINDS for s in NETS["seeds"]}
    of, winds = {}, {}
    for n, net in nets.items():
        q, wind = drawn(net, pictures[test], told[test], rng)
        of[n] = score(q, true)
        off = np.median(wind, 1) - np.log(plumes.wind[test])
        winds[n] = dict(
            off=float(np.sqrt((off**2).mean())), bar=float(np.median(wind.std(1)))
        )
    other = turned(plumes, ground, rates)
    for n, net in nets.items():
        of[f"{n}_turned"] = score(drawn(net, other, told[test], rng)[0], true)
    q, wind = by_fit_in(plumes, rates, told, rng)
    off = np.median(wind, 1) - np.log(plumes.wind[test])
    of["fit_in"] = score(q, true)
    winds["fit_in"] = dict(off=float(np.sqrt((off**2).mean())))
    own_bars, short, k, own = by_fit(plumes, rates, told, rng)
    of["fit"], of["short"] = score(own_bars, true), score(short, true)

    _, reading = station(ground, plumes)
    picture = jnp.array(cells(reading))
    mcmc, given = (
        sampler("normal"),
        (reader, picture, WIND, WINDS["error"], jnp.array(k)),
    )
    z = first(reader, reading, ground)
    start = begin("normal", z, WIND)
    sampled = draws(mcmc, SAMPLING["seed"], start, *given)
    kicks = np.exp(own * rng.normal(size=len(sampled["rate"])))
    one = {
        n: [
            np.exp(v[0]).tolist()
            for v in drawn(net, np.array(picture)[None], np.array([WIND]), rng)
        ]
        for n, net in nets.items()
        if n.endswith("_1")
    }
    few = slice(None, None, 5)
    net, guess = nets["ragged_1"], first_guess(reading, ground)
    wait = lambda out: jax.block_until_ready(out)
    many = jnp.array(np.repeat(pictures, 5, 0)), jnp.array(np.repeat(told, 5))
    wait(answers(net, *many))
    save(
        "amortised",
        dict(
            rate=MASK["station"]["rate"],
            wind=WIND,
            levels=list(CONFIG["levels"]),
            true=rates[test].tolist(),
            of=of,
            winds=winds,
            given=float(np.sqrt((np.log(told / plumes.wind)[test] ** 2).mean())),
            station=dict(
                reading=np.array(picture).tolist(),
                sampled=[sampled["rate"][few].tolist(), sampled["wind"][few].tolist()],
                own=[
                    (sampled["rate"] * kicks)[few].tolist(),
                    sampled["wind"][few].tolist(),
                ],
            )
            | {n: [v[:: CONFIG["draws"] // 400] for v in q] for n, q in one.items()},
            seconds=dict(
                net=median_seconds(lambda: wait(answers(net, *many))) / len(many[1]),
                fit=median_seconds(
                    lambda: wait(best_fit(reader, picture, guess, STRAIGHT))
                ),
                sampler=median_seconds(lambda: draws(mcmc, 1, start, *given)),
            ),
            strangers=strangers(ground, reader, nets, rng),
            stopped=stopped(
                plumes, ground, nets, np.random.default_rng(CONFIG["seed"])
            ),
            leans=leans(net, pictures, plumes, rates, rng),
            beyond=beyond(ground, plumes, net, rng),
            published=published(ground, nets, rng),
        ),
    )
