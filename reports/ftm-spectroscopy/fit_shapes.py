"""What tutorial 7.2 needs to know before there is a table: shapes, feet and steps, for the light that crosses the whole column twice.

PYTHONPATH=../../src uv run python fit_shapes.py
"""

import json

import numpy as np
from column import ATM, HERE, atmosphere, gas_lines, widths
from fast import sum_of_lines
from scipy.interpolate import PchipInterpolator

from geobench.tutorials.settings import read_settings


ASKED = read_settings(__file__)
LOW, HIGH = ASKED["stretch"]
PATH = 1 + 1 / np.cos(np.radians(ASKED["sun"]))


def column_depth(nu, gas, air, wing=25.0, slower=1.0, collisions=1.0):
    """The optical depth of the methane straight up."""
    total = 0.0
    for p, t, n in zip(
        air.p_pa, air.t_k, air.air_column() * air.vmr["CH4"], strict=True
    ):
        total = total + float(n) * at(
            nu, gas, float(t), float(p) / ATM, wing, slower, collisions
        )
    return total


def at(nu, gas, t, p, wing=25.0, slower=1.0, collisions=1.0):
    """The cross-section at one height, with the molecules slowed down or without some of their collisions if asked."""
    centre, size, sigma, gamma = widths(gas, 0.0, t, p)
    step = float(nu[1] - nu[0])
    return sum_of_lines(
        float(nu[0]),
        step,
        nu.size,
        centre,
        size,
        sigma / slower,
        gamma * collisions,
        wing,
    )


def lost(depth):
    """The share of the light that the gas takes."""
    return 1 - np.exp(-PATH * depth)


def same_light(depth):
    """How much methane takes a given share of the light, as a function of that share: percent more or less than in `depth`."""
    amounts = np.r_[np.arange(0.1, 3, 0.02), np.geomspace(3, 30, 40)]
    return PchipInterpolator(
        [float(lost(a * depth).mean()) for a in amounts], 100 * (amounts - 1)
    )


if __name__ == "__main__":
    air = atmosphere()
    step = ASKED["fine"]
    nu = LOW + step * np.arange(round((HIGH - LOW) / step))
    gas = gas_lines("CH4", LOW - 25, HIGH + 25, ASKED["weakest"])
    truth = column_depth(nu, gas, air)
    whole = float(lost(truth).mean())
    more = float(lost(1.01 * truth).mean())  # with 1 % more methane
    per_percent = more - whole
    percent = same_light(truth)
    level = float(percent(lost(truth).mean()))
    assert abs(level) < 1e-3, level

    rows = []
    wide = ASKED["pixel"] * (LOW + HIGH) ** 2 / 4 / 1e7  # cm-1
    pixels = int((HIGH - LOW) // wide)
    size = int(round(wide / step))
    fine = lost(truth)[: pixels * size].reshape(pixels, size)
    for s in ASKED["steps"]:
        every = int(round(s / step))
        means = [float(lost(truth[start::every]).mean()) for start in range(every)]
        one = [
            np.abs(fine[:, start % every :: every].mean(1) - fine.mean(1)).max()
            for start in range(every)
            if every <= size // 2
        ]
        rows.append(
            dict(
                step=s,
                low=min(means),
                high=max(means),
                error=float(np.sqrt(np.mean(percent(means) ** 2))),
                pixel=float(np.max(one)) if one else None,
            )
        )

    coarse = nu[::10]
    cut = {}
    far = gas_lines(
        "CH4", LOW - ASKED["wings"][-1], HIGH + ASKED["wings"][-1], ASKED["weakest"]
    )
    for wing in ASKED["wings"]:
        depth = column_depth(coarse, far, air, wing=wing)
        ground = at(coarse, far, float(air.t_k[0]), float(air.p_pa[0]) / ATM, wing)
        cut[wing] = dict(
            lost=float(lost(depth).mean()),
            least=float(ground.min()),
            middle=float(np.median(ground)),
            ground=ground,
        )

    still = column_depth(nu, gas, air, slower=ASKED["slow"])
    alone = column_depth(nu, gas, air, collisions=0.0)
    kinds = {
        k: dict(
            lost=float(lost(v).mean()),
            percent=float(percent(lost(v).mean())),
            read=float(same_light(v)(whole)),
        )
        for k, v in dict(both=truth, collisions=still, speed=alone).items()
    }

    a, b = (int(round((v - LOW) / step)) for v in ASKED["shown"])
    out = dict(
        path=float(PATH),
        lost=whole,
        per_percent=per_percent,
        count=len(gas[0]["nu"]),
        steps=rows,
        pixel=wide,
        kinds=kinds,
        wings={
            str(w): {k: v for k, v in c.items() if k != "ground"}
            for w, c in cut.items()
        },
    )
    (HERE / "fits/shapes.json").write_text(json.dumps(out))
    np.savez_compressed(
        HERE / "fits/shapes.npz",
        nu=nu,
        depth=truth.astype("f4"),
        coarse=coarse,
        ground=np.stack([c["ground"] for c in cut.values()]).astype("f4"),
        shown=lost(truth)[a:b].astype("f4"),
        still=lost(still)[a:b].astype("f4"),
        alone=lost(alone)[a:b].astype("f4"),
    )
    print(json.dumps(out, indent=1))
