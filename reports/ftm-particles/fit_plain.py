"""The numbers of tutorial 5.2 from the plain of 1956: three recipes against the gas at the
ground, the gas on the towers, and the widths."""

from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context

import numpy as np
from particles import (
    ARCS,
    GRASS,
    HEIGHTS,
    NOSE,
    SOURCE,
    air,
    factor,
    profile,
    releases,
    save,
    widths,
    wind_at,
)
from plumax.gauss_plume import STABILITY_CLASSES, golder_stability_class

from geobench.tutorials.settings import read_settings


CONFIG = read_settings(__file__)
KEPT = ("plumax", "flexpart", f"law {CONFIG['shown']:g}", f"walk {CONFIG['shown']:g}")  # on the towers
LETTERS = "".join(STABILITY_CLASSES)


def kinds(day):
    """Every model that is run: its name, its recipe, S, the top of the air, and if it walks."""
    some = CONFIG["schmidt"]
    out = [("plumax", "plumax", 1.0, None, False), ("flexpart", "flexpart", 1.0, None, False)]
    out += [(f"law {s:g}", "law", s, None, False) for s in some]
    out += [(f"walk {s:g}", "law", s, None, True) for s in CONFIG["walked"]]
    if day:
        out += [(f"{k} top {t:g}", k, s, t, False) for t in CONFIG["tops"] for k, s in (("plumax", 1.0), ("law", CONFIG["shown"]))]
    return out


def one(job):
    """One release under every model: the gas at the samplers over the leak [s/m2], the
    widths, and the gas by height at the towers."""
    import jax
    import jax.numpy as jnp
    from recipes import recipe, to_arcs

    k, star, inverse = job
    out = {}
    for name, kind, s, top, walks in kinds(inverse < 0):
        model = recipe(kind, star, inverse, s, top)
        high, beside = np.asarray(
            to_arcs(model, jax.random.PRNGKey(CONFIG["seed"] + k), SOURCE, jnp.asarray(ARCS), CONFIG["count"], CONFIG["most"], walks)
        )
        # a particle that crosses a layer at the speed U stays in each metre for 1/U
        slow = 1 / np.asarray(model.wind(jnp.asarray(high)))
        half = np.array(CONFIG["window"])[:, None]
        near = np.abs(high - NOSE) < half
        wind = float(model.wind(jnp.asarray(NOSE)))
        edges = np.array(CONFIG["towers"]["edges"])
        a = list(ARCS).index(CONFIG["towers"]["arc"])
        here = np.isfinite(high[a])
        layers = np.histogram(high[a][here], edges, weights=slow[a][here])[0]
        out[name] = dict(
            # where nobody came by, half a particle, so that the logarithm exists
            under=(np.maximum(np.where(near, slow, 0).sum(1), 0.5 / wind) / CONFIG["count"] / (2 * half[:, 0])).tolist(),
            wide=np.nanstd(beside, 1).tolist(),
            tower=(layers / CONFIG["count"] / np.diff(edges)).tolist(),
            tall=float(np.sqrt(np.average(high[a][here] ** 2, weights=slow[a][here]))),
            late=float(np.isnan(high[-1]).mean()),
        )
    return k, out


def say(miss):
    """A model against the plain: `miss` holds differences of logarithms, releases by arcs."""
    return dict(
        middle=float(np.exp(np.median(miss))),
        by_arc=np.exp(np.median(miss, 0)),
        likely=np.exp(np.quantile(miss, GRASS["likely"], 0)),
        twofold=float(np.mean(np.abs(miss) <= np.log(2))),
        factor=factor(miss),
    )


if __name__ == "__main__":
    from fit_ground import felt, upright  # chapter 3: the same gas by Briggs' curves
    from recipes import ROUGH

    d = releases()
    at = np.flatnonzero(d["whole"])
    jobs = [(int(k), *air(d["wind"][k], d["temperature"][k], ROUGH)) for k in at]
    with ProcessPoolExecutor(CONFIG["workers"], mp_context=get_context("spawn")) as pool:
        runs = dict(pool.map(one, jobs))
    seen = d["under"][at] / 1000 / d["rate"][at][:, None]
    warm = np.array([j[2] < 0 for j in jobs])
    briggs = []
    for k, star, inverse in jobs:
        wide, tall = widths(LETTERS[int(golder_stability_class(inverse, ROUGH))], ARCS)
        wind = wind_at(d["wind"][k])
        briggs.append([upright(NOSE, s) / felt(wind, s) for s in tall])
    out = dict(arcs=ARCS, releases=dict(day=int(warm.sum()), night=int((~warm).sum())), groups={})
    for group, here in dict(day=warm, night=~warm, all=np.ones(len(at), bool)).items():
        names = [n for n in runs[at[np.flatnonzero(here)[0]]] if all(n in runs[k] for k in at[here])]
        rows = {n: say(np.log(np.array([runs[k][n]["under"] for k in at[here]]) / seen[here])) for n in names}
        rows["letters"] = say(np.log(np.array(briggs)[here] / seen[here]))
        for n in names:
            rows[n]["wide"] = say(np.log(np.array([runs[k][n]["wide"] for k in at[here]]) / d["wide"][at[here]]))
            rows[n]["late"] = float(np.mean([runs[k][n]["late"] for k in at[here]]))
        out["groups"][group] = rows
        print(group, int(here.sum()))
        for n, r in rows.items():
            print("  ", n.ljust(16), np.round(r["by_arc"], 2), round(r["middle"], 2), "x2", round(r["twofold"], 2), "factor", round(r["factor"], 2), "late", round(r.get("late", 0), 3), "wide", np.round(r["wide"]["by_arc"], 2) if "wide" in r else "")
    # S chosen on every second release and judged on the others
    def chosen(kind, tried):
        miss = {s: np.log(np.array([runs[k][f"{kind} {s:g}"]["under"] for k in at]) / seen) for s in tried}
        held, picks = np.zeros_like(seen), []
        for turn in (0, 1):
            learn = np.arange(len(at)) % 2 == turn
            best = min(miss, key=lambda s: factor(miss[s][learn]))
            held[~learn], picks = miss[best][~learn], [*picks, best]
        return dict(picks=picks) | say(held)
    out["held"] = dict(law=chosen("law", CONFIG["schmidt"]), walk=chosen("walk", CONFIG["walked"]))
    print("held", {k: (v["picks"], v["factor"], v["twofold"]) for k, v in out["held"].items()})
    rule = CONFIG["towers"]
    towers = {}
    a = list(ARCS).index(rule["arc"])
    for i, k in enumerate(at):
        held = profile(d["towers"][k])
        if held is None:
            continue
        # the towers stand on an arc: their gas, scaled so that 1.5 m is the arc's
        scale = seen[i, a] / np.interp(NOSE, HEIGHTS, held)
        towers[str(d["runs"][k])] = dict(seen=held * scale, warm=bool(warm[i])) | {n: runs[k][n]["tower"] for n in KEPT}
    # the lowest and the highest sampler against the layers that they hang in, by day
    sunny = [r for r in towers.values() if r["warm"]]
    layers = np.searchsorted(rule["edges"], [HEIGHTS[0], HEIGHTS[-1]]) - 1
    ends = {
        n: [float(np.median([r[n][j] / r["seen"][i] for r in sunny])) for i, j in zip((0, -1), layers, strict=True)]
        for n in KEPT[:3]
    }
    print("towers by day, lowest and highest", len(sunny), ends)
    out["towers"] = dict(heights=HEIGHTS, edges=rule["edges"], rows=towers, ends=ends, sunny=len(sunny))
    save("plain", out)
