"""The numbers of tutorial 5.1: how long a gust lasts, from the vane and the widths of 1956."""

import numpy as np
from particles import ARCS, CONFIG as SHARED, GRASS, air, factor, releases, save, widths
from plumax.gauss_plume import STABILITY_CLASSES, golder_stability_class
from scipy.optimize import minimize_scalar

from geobench.tutorials.settings import read_settings
from geobench.worlds.referees.gust_spread import gust_spread


CONFIG = read_settings(__file__)
LETTERS = "".join(STABILITY_CLASSES)


def spread(vane, wind, memory, unit):
    """The width at each arc from the gusts of the vane: σ_y = Taylor(x; σ_θ, L), with the
    memory in metres, or in seconds and then L = U τ."""
    way = memory if unit == "metres" else memory * wind[:, None]
    return gust_spread(ARCS, vane[:, None], way)


def memory(d, here, unit):
    """The memory whose widths are closest to the measured ones, in logarithms."""
    wide, vane, wind = d["wide"][here], d["gusts"][here], d["speed"][here]
    miss = lambda p: np.mean(np.log(spread(vane, wind, np.exp(p), unit) / wide) ** 2)
    best = minimize_scalar(miss, bounds=np.log(CONFIG["search"]), method="bounded")
    return float(np.exp(best.x))


def line(d, here, vane, slope=None):
    """a and b of σ_y = a x^b, times the vane's gusts if `vane`."""
    y = np.log(d["wide"][here]) - (np.log(d["gusts"][here])[:, None] if vane else 0)
    x = np.log(ARCS)
    b = np.mean((y - y.mean()) * (x - x.mean())) / np.var(x) if slope is None else slope
    return np.exp(y.mean() - b * x.mean()), b


def rules(d, learn, test):
    """What each rule says of the widths of the releases `test`, with its numbers learned
    from the releases `learn`."""
    vane, wind = d["gusts"][test], d["speed"][test]
    gusts = vane[:, None]
    out = {}
    for unit in ("metres", "seconds"):
        out[unit] = spread(vane, wind, memory(d, learn, unit), unit)
    a, b = line(d, learn, True)
    out["vane_power"] = gusts * a * ARCS**b
    a, _ = line(d, learn, True, 0.5)
    out["walk"] = gusts * a * ARCS**0.5
    a, b = line(d, learn, False)
    out["power"] = np.tile(a * ARCS**b, (len(vane), 1))
    out["straight"] = gusts * ARCS
    out["letters"] = np.array([widths(m, ARCS)[0] for m in d["letter"][test]])
    return out


def judge(d, here):
    """Each release told from all the others of its group: the differences of the
    logarithms, for each rule."""
    at = np.flatnonzero(here)
    said = [rules(d, at[at != k], np.array([k])) for k in at]
    return {
        r: np.log(np.array([s[r][0] for s in said]) / d["wide"][at]) for r in said[0]
    }


def steps():
    """Three ways to take a step, with the same gusts: the spread in the end."""
    rule = CONFIG["steps"]
    size, last, many = rule["size"], rule["memory"], rule["count"]
    rng = np.random.default_rng(rule["seed"])
    rows = []
    for step in rule["tried"]:
        keep, count = np.exp(-step / last), round(rule["until"] / step)
        gust = size * rng.normal(size=many)
        place = dict(fresh=np.zeros(many), walk=np.zeros(many), memory=np.zeros(many))
        for _ in range(count):
            toss = rng.normal(size=many)
            # a new wind in every step; a walk with K = σ² τ; a gust that fades
            place["fresh"] += size * toss * step
            place["walk"] += np.sqrt(2 * size**2 * last * step) * toss
            gust = keep * gust + size * np.sqrt(1 - keep**2) * toss
            place["memory"] += gust * step
        rows.append(dict(step=step) | {n: float(p.std()) for n, p in place.items()})
    return dict(rows=rows, law=float(gust_spread(rule["until"], size, last)))


if __name__ == "__main__":
    d = releases()
    d["gusts"] = np.radians(d["vane"][:, 0, 2])
    inverse = np.array(
        [air(w, t, CONFIG["roughness"])[1] for w, t in zip(d["wind"], d["temperature"], strict=True)]
    )
    d["letter"] = np.array(
        [LETTERS[int(golder_stability_class(i, CONFIG["roughness"]))] for i in inverse]
    )
    good = d["whole"] & np.isfinite(d["gusts"]) & np.isfinite(d["wide"]).all(1)
    windy = d["speed"] >= CONFIG["calm"]
    groups = dict(
        day=good & d["day"], night=good & ~d["day"] & windy, calm=good & ~d["day"] & ~windy
    )
    print({n: int(g.sum()) for n, g in groups.items()}, int((good & d["day"] & ~windy).sum()))
    rng = np.random.default_rng(CONFIG["redraws"]["seed"])
    out = dict(arcs=ARCS, steps=steps(), groups={})
    for name, here in groups.items():
        at = np.flatnonzero(here)
        share = d["wide"][at] / (d["gusts"][at][:, None] * ARCS)
        draws = rng.integers(len(at), size=(CONFIG["redraws"]["count"], len(at)))
        missed = judge(d, here)
        new = np.array([[memory(d, at[k], u) for u in ("metres", "seconds")] for k in draws[: CONFIG["redraws"]["memory"]]])
        out["groups"][name] = dict(
            count=len(at),
            runs=d["runs"][at].tolist(),
            wind=d["speed"][at],
            gusts=d["vane"][at, 0, 2],
            wide=d["wide"][at],
            share=dict(middle=np.median(share, 0), likely=np.quantile(share, GRASS["likely"], 0)),
            memory={u: memory(d, at, u) for u in ("metres", "seconds")},
            range={u: np.quantile(new[:, i], CONFIG["redraws"]["range"]) for i, u in enumerate(("metres", "seconds"))},
            slope=np.median(np.diff(np.log(d["wide"][at]), axis=1) / np.log(2), 0),
            factor={r: factor(m) for r, m in missed.items()},
            likely={
                r: np.quantile(
                    np.exp(np.sqrt((m[draws] ** 2).mean((1, 2)))), GRASS["likely"]
                )
                for r, m in missed.items()
            },
            by_arc={r: np.exp(np.median(m, 0)) for r, m in missed.items()},
            # a rule against "metres": in how many redraws of the releases it does worse
            worse={
                r: float(
                    np.mean(
                        (m[draws] ** 2).mean((1, 2))
                        > (missed["metres"][draws] ** 2).mean((1, 2))
                    )
                )
                for r, m in missed.items()
                if r != "metres"
            },
        )
        g = out["groups"][name]
        # a of σ_y = σ_θ a √x
        g["walk"] = line(d, at, True, 0.5)[0]
        # a walk that is right at one arc, and what it says of the others
        g["tuned"] = np.median(
            d["wide"][at][:, [list(ARCS).index(CONFIG["tuned"])]]
            * np.sqrt(ARCS / CONFIG["tuned"])
            / d["wide"][at],
            0,
        )
        print(name, {k: g[k] for k in ("count", "memory", "range", "slope", "factor", "by_arc", "worse", "tuned")}, g["share"])
    print(out["steps"])
    save("memory", out)
