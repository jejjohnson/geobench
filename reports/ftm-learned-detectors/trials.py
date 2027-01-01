"""Leaks of three shapes in a scene, and which of them a detector finds: the judge of
chapter 13, which keeps the answer for each leak."""

import numpy as np
from grounds import HUNT, look
from hunt import RATES, Leaks, crossing, finds, line_for
from puffs import ragged

from geobench.tutorials.settings import read_settings


CONFIG = read_settings(__file__)
OWN = HUNT["leaks"]["own"]


class Places(Leaks):
    """Leaks of any shape in clean places that don't lie on each other. `shape(rng)`
    gives the gas of 1 kg/h on a small picture."""

    def __init__(self, scene, shape, rng, each):
        self.gas, self.names = np.zeros(scene.shape), np.zeros(scene.shape, int)
        taken, self.count, tries = ~scene.clean, 0, 0
        one = shape(rng)
        while self.count < each and tries < 50000:
            tries += 1
            own = one > OWN * one.max()
            r, c = (
                rng.integers(0, max(n - m, 0) + 1)
                for n, m in zip(scene.shape, one.shape, strict=True)
            )
            box = slice(r, r + one.shape[0]), slice(c, c + one.shape[1])
            if taken[box].shape != one.shape or (taken[box] & own).any():
                continue
            self.count += 1
            # Keeps two pixels free on one diagonal. It isn't a full border: at most one
            # pair in a trial touches, and without it no number of a trial moves by
            # more than 8 %
            taken[box] |= np.pad(own, 2)[:-4, :-4] | np.pad(own, 2)[4:, 4:] | own
            self.gas[box] += np.where(own, one, 0)
            self.names[box][own] = self.count
            one = shape(rng)


def ragged_shape(scene, wind):
    """Puffs in a wandering wind, cut to where there is gas."""

    def shape(rng):
        one = ragged(rng, scene.unit, scene.size, wind, CONFIG["reach"])
        return cropped(one)

    return shape


def cropped(one):
    """The box that holds a leak."""
    r, c = (np.flatnonzero((one > OWN * one.max()).any(k)) for k in (1, 0))
    return one[r[0] : r[-1] + 1, c[0] : c[-1] + 1]


def layouts(scene, shape="smooth", count=None, seed=None):
    """The leaks that a trial uses: those of chapter 13 if they are smooth."""
    rule = HUNT["leaks"]
    count = count or rule["layouts"]
    if shape == "smooth":
        seeds = np.random.SeedSequence(rule["seed"]).spawn(count)
        return [Leaks(scene, s) for s in seeds]
    if shape == "ragged":
        shape = ragged_shape(scene, rule["wind"])
    seeds = np.random.SeedSequence(seed or CONFIG["seed"]).spawn(count)
    return [Places(scene, shape, np.random.default_rng(s), rule["each"]) for s in seeds]


def upside_down(pictures):
    """The pictures of a ground with the filter's map turned over. There is no gas
    below zero, so what a detector finds there is false."""
    return pictures * np.array([-1, 1, 1], "float32")[:, None, None]


def ask(scene, methods, leaks, falses=(HUNT["wrong"],), rates=RATES):
    """Put leaks of every size into a scene and ask some methods for them.

    A method turns the pictures of `look` and ln(light) into a map, of which more is
    more like gas; all its numbers are above zero. Gives for each method and number of
    false finds the line and who was found, (leak, rate). The lines of
    `turned` give as many finds on the ground upside down."""
    clean = scene.clean
    empty = look(scene.ln, scene)[0]
    before = {n: m(empty, scene.ln) for n, m in methods.items()}
    lines = {n: {f: line_for(b, clean, f) for f in falses} for n, b in before.items()}
    for n, m in methods.items():
        map_ = m(upside_down(empty), scene.ln)
        lines[n] |= {f"turned {f}": line_for(map_, clean, f) for f in falses}
    falses = list(lines[n])
    old = {
        n: {f: finds(b, z, clean)[0] for f, z in lines[n].items()}
        for n, b in before.items()
    }
    hits = {n: {f: [] for f in falses} for n in methods}
    for one in leaks:
        found = {
            n: {f: np.zeros((one.count, len(rates)), bool) for f in falses}
            for n in methods
        }
        for k, rate in enumerate(rates):
            ln = scene.ln + scene.darker(rate * one.gas)
            pictures = look(ln, scene)[0]
            for n, method in methods.items():
                after = method(pictures, ln)
                for f, z in lines[n].items():
                    new = finds(after, z, clean)[0] & ~old[n][f]
                    who = np.setdiff1d(one.names[new], [0])
                    found[n][f][who - 1, k] = True
        for n in methods:
            for f in falses:
                hits[n][f].append(found[n][f])
    return {
        n: {f: dict(line=lines[n][f], hits=np.concatenate(hits[n][f])) for f in falses}
        for n in methods
    }


def half(hits, rates=RATES, seed=CONFIG["redraws"], tries=HUNT["tries"]):
    """The leak that is found half of the time, and 8 of 10 redraws of the leaks."""
    rng = np.random.default_rng(seed)
    redrawn = [
        crossing(rates, hits[rng.integers(0, len(hits), len(hits))].mean(0))
        for _ in range(tries)
    ]
    redrawn = np.nan_to_num(redrawn, nan=rates[-1]).tolist()
    middle = crossing(rates, hits.mean(0))
    return dict(
        half=middle if np.isfinite(middle) else None,
        likely=redrawn and np.quantile(redrawn, [0.1, 0.9]).tolist(),
        share=hits.mean(0).tolist(),
    )
