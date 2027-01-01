"""Tutorial 13.4: a plume that is part of its own background, and how often to go back."""

import numpy as np
from hunt import Scene, plume, save, weigh
from numpy.lib.stride_tricks import sliding_window_view
from scipy.ndimage import binary_dilation, gaussian_filter

from geobench.tutorials.settings import read_settings


CONFIG = read_settings(__file__)


def read(values, learn, scene, columns):
    """The filter of a small scene, learned from the pixels in `learn`: the readings and
    the noise it expects. With `columns` every detector column has a zero of its own."""
    some = np.where(learn[..., None], values, np.nan)
    x = values - np.nanmean(some, axis=0 if columns else (0, 1))
    weights, noise = weigh(np.cov(x[learn].T), scene.faint)
    return x @ weights, noise


def rich(readings, noise):
    """The pixels that look like gas in a blurred map, and a little around them."""
    smooth = gaussian_filter(readings, CONFIG["blur"])
    return binary_dilation(smooth > CONFIG["line"] * noise, iterations=CONFIG["grow"])


def leave_out(values, scene, columns, rounds):
    """Each round learns from the pixels that the last one called clean."""
    learn, out = np.ones(values.shape[:2], bool), []
    for _ in range(rounds):
        readings, noise = read(values, learn, scene, columns)
        out.append(readings)
        mask = ~rich(readings, noise)
        # a column without a clean pixel keeps its old zero
        learn = mask | ~mask.any(0)
    return out, ~learn


def take_away(values, scene, columns, rounds):
    """Each round learns from all pixels, less the gas that the last one found."""
    gas, out = np.zeros(values.shape[:2]), []
    everything = np.ones(values.shape[:2], bool)
    for _ in range(rounds):
        cleaned = values - gas[..., None] * scene.faint
        some = cleaned - cleaned.mean(0 if columns else (0, 1))
        weights, noise = weigh(np.cov(some[everything].T), scene.faint)
        level = cleaned.mean(0 if columns else (0, 1))
        readings = (values - level) @ weights
        out.append(readings)
        gas = np.where(rich(readings, noise), np.maximum(readings, 0), 0)
    return out


if __name__ == "__main__":
    s = Scene("desert")
    (rows, columns), step = CONFIG["piece"], CONFIG["step"]
    free = sliding_window_view(s.clean, (rows, columns))[::step, ::step].all((2, 3))
    rng = np.random.default_rng(CONFIG["seed"])
    places = step * np.argwhere(free)
    places = places[rng.choice(len(places), CONFIG["places"], replace=False)]
    edge, rounds = CONFIG["edge"], CONFIG["rounds"]
    result, shown = [], {}
    for along in (False, True):  # the wind across the flight, or along it
        long, wide = (rows, columns) if along else (columns, rows)
        one = np.zeros((rows, columns))
        cone = plume(s, CONFIG["wind"], long - 2 * edge, wide - 2 * edge - 1)
        cone = cone.T if along else cone
        one[edge : edge + cone.shape[0], edge : edge + cone.shape[1]] = cone
        for rate in CONFIG["rates"]:
            gas = rate * one
            mine = gas > CONFIG["counts"]
            clean = gas < CONFIG["clean"]
            darker, runs = s.darker(gas), []
            mixed = np.random.default_rng(CONFIG["seed"]).permutation(gas.size)
            for number, (r, c) in enumerate(places):
                empty = s.ln[r : r + rows, c : c + columns]
                full = empty + darker
                share = lambda m, mine=mine, gas=gas: float(
                    m[mine].sum() / gas[mine].sum()
                )
                run = {}
                for zeros in (False, True):
                    learn = clean | ~clean.any(0) if zeros else clean
                    left, mask = leave_out(full, s, zeros, rounds)
                    less = take_away(full, s, zeros, rounds)
                    known, _ = read(full, learn, s, zeros)
                    # the first pass over a plume that keeps to the fingerprint: gas
                    # whose lines never saturate
                    everything = np.ones(clean.shape, bool)
                    straight, _ = read(
                        empty + gas[..., None] * s.faint, everything, s, zeros
                    )
                    # and over the same gas in pixels all over the piece
                    apart = gas.ravel()[mixed].reshape(gas.shape)
                    loose, _ = read(
                        empty + apart[..., None] * s.faint, everything, s, zeros
                    )
                    name = "zeros" if zeros else "one"
                    run[name] = dict(
                        left=[share(m) for m in left],
                        less=[share(m) for m in less],
                        known=share(known),
                        straight=share(straight),
                        loose=share(loose, apart > CONFIG["counts"], apart),
                        masked=float(mask.mean()),
                    )
                    if (rate, number) == tuple(CONFIG["shown"].values()) and zeros:
                        way = "along" if along else "across"
                        shown[way] = dict(
                            truth=gas.tolist(), rounds=[m.tolist() for m in left]
                        )
                runs.append(run)
            collect = lambda name, what, runs=runs: np.quantile(
                [run[name][what] for run in runs], [0.5, 0.1, 0.9], axis=0
            ).tolist()
            result.append(
                dict(
                    along=along,
                    rate=rate,
                    share=float(mine.mean()),
                    mean=float(gas.mean()),
                    # what is left if only the mean is wrong
                    law=float(1 - gas.mean() / gas[mine].mean()),
                    column=float((gas[:, gas.sum(0).argmax()]).mean()),
                )
                | {
                    name: {
                        what: collect(name, what)
                        for what in (
                            "left",
                            "less",
                            "known",
                            "straight",
                            "loose",
                            "masked",
                        )
                    }
                    for name in ("one", "zeros")
                }
            )

    # the twelve published plumes, in the whole scene: read by a filter that learned from
    # every pixel, and from the clean ones
    everything = np.ones(s.shape, bool)
    first, noise = read(s.ln, everything, s, True)
    second, _ = read(s.ln, s.clean, s, True)
    real, (north, south, west, east) = [], CONFIG["box"]
    for p in s.published:
        box = tuple(
            slice(max(p[a] - n, 0), p[a] + m)
            for a, n, m in (("row", north, south), ("column", west, east))
        )
        mine = ~s.clean[box] & (second[box] > CONFIG["sure"] * noise)
        if mine.sum() >= CONFIG["least"]:
            real.append(
                dict(
                    name=p["name"],
                    pixels=int(mine.sum()),
                    first=float(first[box][mine].mean()),
                    second=float(second[box][mine].mean()),
                )
            )
    save(
        "two_passes",
        dict(
            piece=CONFIG["piece"],
            bands=s.bands,
            unit=s.unit,
            pixel=s.size,
            places=len(places),
            result=result,
            shown=shown,
            real=real,
            noise=noise,
            dirty=float((~s.clean).mean()),
        ),
    )
