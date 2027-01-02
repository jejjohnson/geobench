"""The numbers of tutorial 6.2: recipes for the mixing, put to the releases of Project
Prairie Grass (chapter 3) by marching the gas downwind, height by height."""

import json

import numpy as np
from grid import HERE, save, widths  # first: it knows where chapter 3 is
from grass import ARCS, air, releases, wind_at
from fit_ground import LETTERS, felt, scores, upright
from geophysix.surface_layer import momentum_correction
from plumax.gauss_plume import golder_stability_class
from plumax.les_fvm import pg_eddy_diffusivity
from plumax.met.surface_layer import phi_h

from geobench.tutorials.settings import read_settings


CONFIG = read_settings(__file__)
ROUGH = json.loads((HERE.parent / "ftm-gaussian-plume/fits/ground.json").read_text())["roughness"]
low, top, count = CONFIG["heights"]
WALLS = np.concatenate([[0], np.geomspace(low, top, count)])  # m, between the layers
MIDDLE, TALL = (WALLS[1:] + WALLS[:-1]) / 2, np.diff(WALLS)
first, many = CONFIG["steps"]
WAY = np.unique(np.concatenate([[0], np.geomspace(first, ARCS[-1], many), ARCS]))


def march(wind, k, loss=0.0):
    """Gas per metre across the wind at the samplers' height, for 1 kg/s, at each arc
    [s/m²]: u ∂C/∂x = ∂/∂z (K ∂C/∂z), backward steps in x, and `loss` C taken by the ground.

    `wind` is [run, layer], `k` is [run, wall between two layers].
    """
    runs, n = wind.shape
    c = np.zeros((runs, n))
    there = np.searchsorted(WALLS, CONFIG["source"]) - 1
    c[:, there] = 1 / (wind[:, there] * TALL[there])
    swap, out = k / np.diff(MIDDLE), []
    for a, b in zip(WAY[:-1], WAY[1:], strict=True):
        under, over = np.zeros((runs, n)), np.zeros((runs, n))
        under[:, 1:], over[:, :-1] = -(b - a) * swap / TALL[1:], -(b - a) * swap / TALL[:-1]
        main, right = wind - under - over, wind * c
        main[:, 0] += (b - a) * loss / TALL[0]
        for i in range(1, n):
            q = under[:, i] / main[:, i - 1]
            main[:, i] -= q * over[:, i - 1]
            right[:, i] -= q * right[:, i - 1]
        c[:, -1] = right[:, -1] / main[:, -1]
        for i in range(n - 2, -1, -1):
            c[:, i] = (right[:, i] - over[:, i] * c[:, i + 1]) / main[:, i]
        if b in ARCS:
            out.append([np.interp(CONFIG["sampler"], MIDDLE, row) for row in c])
    return np.array(out).T


def table(ratio, day):
    """What a recipe says over what was measured: by arc, and over everything."""
    logs = np.log(ratio)
    part = lambda who: dict(
        middle=np.exp(np.median(logs[who], 0)),
        likely=np.exp(np.quantile(logs[who], [0.1, 0.9], axis=0)),
        twofold=float(np.mean(np.abs(logs[who]) <= np.log(2))),
    )
    return dict(day=part(day), night=part(~day), all=scores(ratio.ravel()), scatter=float(logs.std()))


if __name__ == "__main__":
    d = releases()
    fitted = np.array([air(w, t, ROUGH) for w, t in zip(d["wind"], d["temperature"], strict=True)])
    use = np.flatnonzero(d["whole"])
    star, inverse = fitted[use].T
    day, masts = d["day"][use], [wind_at(d["wind"][k]) for k in use]
    measured = d["under"][use] / 1000 / d["rate"][use][:, None]

    # the wind of each release by the law of its mast, and the recipes for K at the walls
    slant, kappa = inverse[:, None], CONFIG["kappa"]
    law = lambda z: np.log(np.maximum(z, 1.2 * ROUGH) / ROUGH) - np.asarray(momentum_correction(z * slant))
    wind = np.maximum(star[:, None] / kappa * law(MIDDLE), CONFIG["calmest"])
    between = WALLS[1:-1]
    swap = np.asarray(phi_h((between * slant).astype("float32")), float)
    similar = kappa * star[:, None] * between / swap
    letters = [LETTERS[int(golder_stability_class(i, ROUGH))] for i in inverse]
    ten = np.array([m(8.0) for m in masts])  # the mast's wind near 10 m
    flat = np.array([float(pg_eddy_diffusivity(k, float(u), CONFIG["constant"]).vertical) for k, u in zip(letters, ten, strict=True)])
    flat = np.repeat(flat[:, None], len(between), 1)
    shear = np.diff(wind, axis=1) / np.diff(MIDDLE)
    rule = CONFIG["smagorinsky"]
    strained = {f"box_{b:.0f}": (rule["share"] * b) ** 2 * shear for b in rule["boxes"]}
    recipes = dict(constant=flat, similar=similar) | strained
    says = {n: march(wind, k) for n, k in recipes.items()}
    bell = []
    for k, mast in zip(letters, masts, strict=True):
        tall = widths(k, ARCS)[1]
        bell.append(upright(CONFIG["sampler"], tall) / np.array([felt(mast, s) for s in tall]))
    says["briggs"] = np.array(bell)

    # learn two numbers: a factor on K, and how fast the ground takes the gas
    factors, losses = (np.linspace(a, b, int(n)) for a, b, n in (CONFIG["stretch"], CONFIG["loss"]))
    tries = np.array([[march(wind, f * similar, v) for v in losses] for f in factors])
    miss = (np.log(tries / measured) ** 2).mean(-1)  # [factor, loss, release]
    order = np.random.default_rng(CONFIG["seed"]).permutation(len(use)) % CONFIG["folds"]
    learned, chosen = {}, {}
    for name, free in dict(factor=miss[:, :1], loss=miss[np.argmin(np.abs(factors - 1))][None], both=miss).items():
        said, rows = np.zeros_like(measured), []
        for fold in range(CONFIG["folds"]):
            a, b = np.unravel_index(np.argmin(free[..., order != fold].mean(-1)), free.shape[:2])
            a = np.argmin(np.abs(factors - 1)) if name == "loss" else a
            rows.append([factors[a], losses[b]])
            said[order == fold] = tries[a, b][order == fold]
        says[name], chosen[name] = said, rows
    out = dict(
        arcs=ARCS, day=day, star=star, inverse=inverse, letters=letters, runs=[str(d["runs"][k]) for k in use],
        measured=measured, says=says, scores={n: table(v / measured, day) for n, v in says.items()},
        learned=chosen, heights=between, factors=factors, losses=losses, valley=np.exp(np.sqrt(miss.mean(-1))),
    )
    # a release of each kind, for the picture of the recipes
    kinds = dict(day=np.flatnonzero(inverse < np.quantile(inverse, 1 / 3)), night=np.flatnonzero(inverse > np.quantile(inverse, 2 / 3)))
    kinds["windy"] = np.setdiff1d(np.arange(len(use)), np.concatenate(list(kinds.values())))
    out["shown"] = []
    for kind in CONFIG["shown"]:
        who = kinds[kind][np.argsort(inverse[kinds[kind]])[len(kinds[kind]) // 2]]
        out["shown"].append(dict(kind=kind, release=int(who), wind=wind[who], middle=MIDDLE, k={n: v[who] for n, v in recipes.items()}))
    save("closures", out)
    for n, v in out["scores"].items():
        print(f"{n:9s} within 2: {v['all']['twofold']:.2f} scatter {v['scatter']:.2f} day", v["day"]["middle"].round(2), "night", v["night"]["middle"].round(2))
    print({n: np.round(v, 3).tolist() for n, v in chosen.items()})
    print([(s["kind"], out["runs"][s["release"]], round(float(inverse[s["release"]]), 4), round(float(star[s["release"]]), 2), letters[s["release"]]) for s in out["shown"]])
