"""Tutorial 13.5: few pixels hold gas and none holds less than none, over ground that is
bright here and dark there."""

import numpy as np
from hunt import (
    HERE,
    Judge,
    Leaks,
    Scene,
    even,
    finds,
    line_for,
    on_light,
    one_ground,
    save,
    weigh,
)

from geobench.tutorials.settings import read_settings


CONFIG = read_settings(__file__)
SCENE = read_settings(HERE / "hunt.py")
CROP = read_settings(HERE.parent / "ftm-matched-filter/ground.py")[
    "crop"
]  # the plumes H to K


def soft(readings, price):
    """min over a >= 0 of (a - reading)^2 / 2 + price * a, for each pixel."""
    return np.maximum(readings - price, 0)


def again(readings, noise):
    """The same with a price for each pixel, set again from what it read last time: high
    where there is little gas, and nearly nothing where there is a lot."""
    rule, out = CONFIG["again"], np.maximum(readings, 0)
    for _ in range(rule["rounds"]):
        out = soft(readings, rule["price"] * noise * noise / (out + noise))
    return out


if __name__ == "__main__":
    s = Scene("desert")
    flat = even(s.ln, s.clean)
    pixels = flat[s.clean]
    weights, noise = weigh(np.cov(pixels.T), s.faint)
    middle = pixels.mean(0)
    rules = {
        "as it is": lambda a: a,
        "not below zero": lambda a: np.maximum(a, 0),
        **{f"price {p:g}": lambda a, p=p: soft(a, p * noise) for p in CONFIG["prices"]},
        "price set again": lambda a: again(a, noise),
    }

    # the mass of leaks that are put into clean ground
    one = Leaks(s, CONFIG["seed"], CONFIG["leaks"])
    rates = np.geomspace(*CONFIG["rates"][:2], CONFIG["rates"][2])
    mass = {name: [] for name in rules}
    error = {name: [] for name in rules}
    for rate in rates:
        gas = rate * one.gas
        read = (even(s.ln + s.darker(gas), s.clean) - middle) @ weights
        for name, rule in rules.items():
            out = rule(read)
            share = np.array(
                [
                    out[one.names == k].sum() / gas[one.names == k].sum()
                    for k in range(1, one.count + 1)
                ]
            )
            mass[name].append(np.quantile(share, [0.5, 0.1, 0.9]).tolist())
            error[name].append(float(np.sqrt(np.mean((out - gas)[s.clean] ** 2))))
    read = (flat - middle) @ weights
    clean = {
        name: dict(
            mean=float(rule(read)[s.clean].mean()),
            above=float((rule(read)[s.clean] > 0).mean()),
            # the same finds at the same number of false ones?
            line=line_for(rule(read) / noise, s.clean, SCENE["wrong"]),
        )
        for name, rule in rules.items()
    }
    same = {
        name: int(
            (
                finds(rule(read) / noise, clean[name]["line"])[0]
                ^ finds(read / noise, clean["as it is"]["line"])[0]
            ).sum()
        )
        for name, rule in rules.items()
    }

    # bright and dark ground: the light, the light with a brightness for each pixel, and
    # the logarithm of the light
    light = np.exp(flat)
    average = light[s.clean].mean(0)
    bright = light @ average / (average @ average)
    dark = np.exp(s.darker(np.array([CONFIG["amount"]]))[0])
    heavy, _ = weigh(np.cov(light[s.clean].T), s.faint * average)
    ways = {
        "the light": lambda x: (x - average) @ heavy,
        "with its brightness": lambda x: (x - average) @ heavy / bright,
        "its logarithm": lambda x: (np.log(x) - middle) @ weights,
    }
    edges = np.quantile(bright[s.clean], np.linspace(0, 1, CONFIG["bins"] + 1))
    ground = []
    for low, high in zip(edges[:-1], edges[1:], strict=True):
        mine = s.clean & (bright >= low) & (bright < high)
        ground.append(
            dict(bright=float(bright[mine].mean()))
            | {
                name: dict(
                    gas=float((way(light * dark) - way(light))[mine].mean()),
                    noise=float(way(light)[mine].std()),
                )
                for name, way in ways.items()
            }
        )
    judge = Judge(s, layouts=CONFIG["layouts"])

    def method(way):
        """A filter on the light, learned anew from the light with the leaks in it."""

        def run(ln):
            x, mean, w, sigma = on_light(ln, s)
            r = x @ mean / (mean @ mean) if way == "with its brightness" else 1.0
            return (x - mean) @ w / r / sigma

        return run

    def logarithm(ln):
        readings, sigma = one_ground(even(ln, s.clean), s.clean, s.faint)
        return readings / sigma

    chance = {
        "the light": judge(method("the light")),
        "with its brightness": judge(method("with its brightness")),
        "its logarithm": judge(logarithm),
    }
    crop = tuple(slice(*CROP[a]) for a in ("rows", "columns"))
    save(
        "sparse",
        dict(
            noise=noise,
            unit=s.unit,
            size=s.size,
            clean_pixels=int(s.clean.sum()),
            wind=SCENE["leaks"]["wind"],
            leaks=one.count,
            pixels=float(
                np.mean([(one.names == k).sum() for k in range(1, one.count + 1)])
            ),
            rates=rates.tolist(),
            mass=mass,
            error=error,
            clean=clean,
            same=same,
            ground=ground,
            chance=chance,
            published=s.published,
            show=CROP,
            maps={name: rule(read)[crop].tolist() for name, rule in rules.items()},
        ),
    )
