"""The numbers of tutorial 4.1: when a row of puffs is a plume."""

import numpy as np
from puffs import RATE, WIND, save, widths

from geobench.tutorials.settings import read_settings


CONFIG = read_settings(__file__)


def ripple(gap):
    """max/mean − 1 of an endless row of equal bells, `gap` widths apart: the first wave
    of its Fourier series, 2 exp(−2π²/gap²)."""
    return 2 * np.exp(-2 * np.pi**2 / gap**2)


def row(letter, at, places):
    """Gas at the ground on the axis of a row of puffs, at the distance `at`.

    C = Σ_k m_k (2π)^(−3/2) / (σ_x σ_y σ_z) · 2 exp(−(x − x_k)² / 2σ_x²), σ_x = σ_y, every
    puff with the widths of its own way, and m_k the gas of the gap that it stands for.
    """
    wide, tall = widths(letter, places)
    mass = RATE / WIND * np.gradient(places)
    bell = np.exp(-0.5 * ((at - places) / wide) ** 2)
    return (2 * mass * bell / ((2 * np.pi) ** 1.5 * wide**2 * tall)).sum()


def steady(letter, at):
    """The same from the plume's formula."""
    wide, tall = widths(letter, at)
    return RATE / (np.pi * WIND * wide * tall)


def rough(letter, at, seconds):
    """How far the gas at one place swings while a row of puffs goes by, over its mean."""
    gap = WIND * seconds
    far = at + CONFIG["dense"]["sigmas"] * widths(letter, at)[0] * 2
    phases = (np.arange(CONFIG["gaps"]["phases"]) + 0.5) / CONFIG["gaps"]["phases"]
    gas = np.array([row(letter, at, gap * (np.arange(far / gap + 1) + p)) for p in phases])
    return (gas.max() - gas.min()) / (2 * gas.mean())


def endless(letter, at):
    """A row of puffs that is as good as endless, and dense, over the plume's formula."""
    rule = CONFIG["dense"]
    wide = widths(letter, at)[0]
    gap = rule["every"] * wide
    # a puff that is no longer a point: start one gap away from the leak
    places = np.arange(gap, at + 3 * rule["sigmas"] * wide, gap)
    return row(letter, at, places) / steady(letter, at)


def how_many(letter):
    """Puffs for a smooth row from `reach[0]` to `reach[1]`: evenly spaced, and with gaps
    that grow as the puffs do."""
    near, far = CONFIG["reach"]
    gap = CONFIG["rule"] * widths(letter, near)[0]
    x = np.geomspace(near, far, CONFIG["steps"])
    grown = np.trapezoid(1 / (CONFIG["rule"] * widths(letter, x)[0]), x)
    return dict(gap=gap, seconds=gap / WIND, even=far / gap, growing=near / gap + grown)


def front(letter, at):
    """When the gas of a leak that has just begun gets to a place: the time at which it
    has reached a share of the steady gas   [s]."""
    wide = widths(letter, at)[0]
    gap = CONFIG["dense"]["every"] * wide
    places = np.arange(gap, at + 2 * CONFIG["dense"]["sigmas"] * wide, gap)
    grown = np.array([row(letter, at, places[: k + 2]) for k in range(len(places) - 1)])
    return np.interp(CONFIG["front"]["share"], grown / grown[-1], places[1:] / WIND)


if __name__ == "__main__":
    gaps, letters = CONFIG["gaps"], CONFIG["letters"]
    over = np.linspace(*gaps["over"])
    x = np.geomspace(*CONFIG["over"])
    out = dict(
        over=over,
        ripple=ripple(over),
        tried={
            m: [
                [dict(gap=g, rough=rough(m, a, g * widths(m, a)[0] / WIND)) for g in gaps["tried"]]
                for a in gaps["at"]
            ]
            for m in letters
        },
        x=x,
        same={m: np.array([endless(m, a) for a in x]) for m in letters},
        many={m: how_many(m) for m in letters},
        beat={str(s): [rough("D", a, s) for a in gaps["at"]] for s in gaps["beats"]},
        front={m: [front(m, a) for a in CONFIG["front"]["at"]] for m in CONFIG["shown"]},
    )
    for m in letters:
        print(
            m,
            {k: round(float(v), 1) for k, v in out["many"][m].items()},
            np.round(out["same"][m][[0, 14, 38, 59]], 3),
        )
    for m in letters:
        print(
            m,
            [
                [
                    (
                        round(float(q["gap"]), 2),
                        round(float(q["rough"]), 4),
                        round(float(ripple(q["gap"])), 4),
                    )
                    for q in r
                ]
                for r in out["tried"][m]
            ],
        )
    print([round(float(ripple(g)), 4) for g in (1, 1.5, 2, 2.5, 3, 4)])
    print("beat", out["beat"])
    save("rows", out)
