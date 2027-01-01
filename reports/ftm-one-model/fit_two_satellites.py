"""The numbers of tutorial 21.3: one leak seen by two satellites that are both a little
wrong. Writes `fits/two_satellites.json`."""

import jax.numpy as jnp
import numpy as np
import plumax.coupled as cpl
from plumax.gauss_plume import ColumnPlume, ColumnPlumeSource, PlumeGeometry
from scipy.stats import norm
from sky import HERE, save

from geobench.tutorials.runs import rms
from geobench.tutorials.settings import read_settings


CONFIG = read_settings(__file__)
MAPS = read_settings(HERE / "make_waits.py")
HOUR = 3600
LEAK, NAMES = CONFIG["leak"], tuple(CONFIG["satellites"])
FAR = norm.ppf((1 + CONFIG["promise"]) / 2)


def pixels(size):
    """The middles of the pixels of a picture, x along the wind and y across [m]."""
    wide, long = CONFIG["ground"]
    x, y = np.meshgrid(
        np.arange(-500 + size / 2, long - 500, size),
        np.arange(-wide / 2 + size / 2, wide / 2, size),
    )
    return np.stack([x.ravel(), y.ravel()], -1), x.shape


def satellites():
    """Both as plumax knows them, with the gas that 1 kg/h puts into each pixel."""
    place = PlumeGeometry(
        location=jnp.zeros(2),
        direction=0.0,
        reference_width=LEAK["width"],
        width_exponent=LEAK["growth"],
    )
    eyes, shapes = [], []
    for name, s in CONFIG["satellites"].items():
        at, shape = pixels(s["pixel"])
        eyes.append(cpl.Instrument(name, at, retrieval_variance=s["noise"] ** 2))
        shapes.append(shape)
    plume = ColumnPlume(initial_width=25.0, upwind_scale=10.0, pixel_size=40.0)
    source = ColumnPlumeSource(plume=plume, geometry=place)
    forward = cpl.build_coupled_forward(source, eyes)
    return forward, shapes


def joined(rates, bars, offset=0.0):
    """The mean of some rates with the weight that each deserves, and its bar. In a
    typical case all that a satellite says is off by a share `offset` of the truth, and
    each has an offset of its own."""
    own = np.asarray(bars)[:, None] ** 2
    weight = 1 / (own + (offset * np.mean(rates, 0)) ** 2)
    return (rates * weight).sum(0) / weight.sum(0), weight.sum(0) ** -0.5


def scored(rate, bar):
    """How often a bar holds the true leak, how long it is and how far off the rate is,
    as shares of the truth."""
    true = LEAK["rate"]
    return dict(
        holds=float(np.mean(np.abs(rate - true) < FAR * bar)),
        bar=float(np.median(bar) / true),
        off=rms(rate / true - 1),
    )


def trials(rng):
    """Many pairs of satellites that see the leak once [kg/h]: what each of the two
    says, and what we make of the two."""
    true, shape = LEAK["rate"], (2, CONFIG["trials"])
    hidden = CONFIG["offset"] * rng.normal(size=shape)
    said = true * (1 + hidden + CONFIG["noise"] * rng.normal(size=shape))
    bars = [CONFIG["noise"] * true] * 2
    ways = {
        "alone": (said[0], np.full(shape[1], bars[0])),
        "noise": joined(said, bars),
        "offset": joined(said, bars, CONFIG["offset"]),
    }
    few = CONFIG["mornings"]
    return dict(
        ways={n: scored(*w) for n, w in ways.items()},
        apart=float(np.median(np.abs(said[0] - said[1])) / true),
        mornings=dict(said=said[:, :few].tolist())
        | {n: [v[:few].tolist() for v in w] for n, w in ways.items()},
    )


def both_sides():
    """What some leaks that both satellites see teach us about their offsets: how well
    we know the difference of the two and their mean. Solved as one big straight line,
    with a rate for each leak and an offset for each satellite."""
    p, out = CONFIG, []
    for count in CONFIG["seen"]:
        # the unknowns: the logarithm of each leak, then the two offsets
        rows = []
        for leak in range(count):
            for s in range(2):
                row = np.zeros(count + 2)
                row[leak] = row[count + s] = 1
                rows.append(row)
        G = np.array(rows) / p["noise"]
        before = np.r_[np.full(count, 1e-6), np.full(2, 1 / p["offset"] ** 2)]
        bars = np.linalg.inv(G.T @ G + np.diag(before))
        size = lambda v, bars=bars, count=count: float(
            np.sqrt(np.array(v) @ bars[count:, count:] @ np.array(v))
        )
        out.append(
            dict(
                count=count,
                difference=size([1, -1]),
                mean=size([0.5, 0.5]),
                leak=float(np.sqrt(bars[0, 0])),
            )
        )
    return out


def waits():
    """How far off a picture of torn gas is, for the part of the plume that counts, and
    how much of that error the next picture repeats some minutes later."""
    with np.load(HERE / "fits/waits.npz") as f:
        line, minutes = f["line"], f["times"] / 60
    way = (np.arange(line.shape[-1]) - MAPS["source"][1] + 0.5) * MAPS["size"]
    out = []
    for far in CONFIG["far"]:
        gas = line[..., (way > 0) & (way < far)].mean(-1)
        off = gas / gas.mean() - 1
        steps = len(minutes)
        again = [
            float((off[:, : steps - k] * off[:, k:]).mean() / (off**2).mean())
            for k in range(steps)
        ]
        two = [rms((off[:, : steps - k] + off[:, k:]) / 2) for k in range(steps)]
        out.append(
            dict(
                far=far, wind=float(1 / gas.mean()), off=rms(off), again=again, two=two
            )
        )
    return dict(minutes=minutes.tolist(), of=out)


def clouds(forward, shapes, rng):
    """A cloud over a part of B's plume. Most of its pixels carry a flag, and the rest
    look fine. What both satellites together say, by what is done about the flags."""
    c, true = CONFIG["cloud"], LEAK["rate"]
    noise = [CONFIG["satellites"][n]["noise"] for n in NAMES]
    lifts = CONFIG["lift"] * rng.normal(size=2)
    seen = [
        np.asarray(h) * true / HOUR + up + size * rng.normal(size=h.shape)
        for h, size, up in zip(forward.responses, noise, lifts, strict=True)
    ]
    eye_b = forward.instruments[1]
    x = np.asarray(eye_b.receptors)[:, 0]
    hidden = (x > c["from"]) & (x < c["to"])
    seen[1] = np.where(hidden, c["reads"] * seen[1], seen[1])
    edge = c["from"] + c["flagged"] * (c["to"] - c["from"])
    whole, partly = (
        np.where(some, int(cpl.QualityFlag.CLOUD), 0)
        for some in (hidden, hidden & (x < edge))
    )
    mean, spread_ = (
        np.asarray(v)
        for v in cpl.default_prior(
            n_instruments=2,
            emission_prior_mean=CONFIG["prior"][0] / HOUR,
            emission_prior_std=CONFIG["prior"][1] / HOUR,
            bias_prior_std=CONFIG["lift"],
        )
    )
    drop = cpl.QualityPolicy()
    widen = cpl.QualityPolicy(
        policy=cpl.FlagPolicy.INFLATE, inflate_factor=CONFIG["widen"]
    )
    out = {}
    for words, flags, policy in (
        ("ignored", whole, None),
        ("widened", whole, widen),
        ("dropped", whole, drop),
        ("missed", partly, drop),
    ):
        b = cpl.Instrument(
            NAMES[1], eye_b.receptors, retrieval_variance=noise[1] ** 2, flags=flags
        )
        out[words] = {}
        for who, eyes in (("B", [b]), ("both", [forward.instruments[0], b])):
            n = len(eyes)
            keep = np.r_[0, np.arange(3 - n, 3)]  # the rate and the lifts of these
            found = cpl.fuse_observations(
                cpl.build_coupled_forward(forward.source, eyes),
                seen[-n:],
                prior_mean=mean[keep],
                prior_covariance=spread_[np.ix_(keep, keep)],
                quality=policy,
            )
            out[words][who] = dict(
                rate=float(found.emission_rate) * HOUR,
                bar=float(found.emission_std) * HOUR,
                lifts=[float(v) for v in found.biases],
                used=int(found.pixels_used[-1]),
            )
    grid_ = lambda v: v.reshape(shapes[1]).tolist()
    return dict(
        of=out, lifts=lifts.tolist(), picture=grid_(seen[1]), flags=grid_(whole)
    )


if __name__ == "__main__":
    rng = np.random.default_rng(CONFIG["seed"])
    save(
        "two_satellites",
        dict(
            rate=LEAK["rate"],
            noise=CONFIG["noise"],
            offset=CONFIG["offset"],
            **trials(rng),
            learned=both_sides(),
            waits=waits(),
            clouds=clouds(*satellites(), rng),
        ),
    )
