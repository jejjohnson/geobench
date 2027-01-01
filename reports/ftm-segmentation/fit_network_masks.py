"""Tutorial 17.9: from a network's probabilities to masks."""

import numpy as np
from fit_shown import CONFIG as SHOWN
from fit_shown import box_of
from fit_two_thresholds import grown, high_for
from logits import Said
from scipy.ndimage import binary_dilation
from scipy.optimize import minimize
from scipy.special import expit, logit
from worlds import CONFIG as RULE
from worlds import World, compare, line_of, pieces, save, summary

from geobench.tutorials.settings import read_settings


CONFIG = read_settings(__file__)


def scored(world, said, draw, part="test", base=None):
    """`judge` of chapter 17, for a mask drawn from a network's logits."""
    old = pieces((draw(said.empty) if base is None else base) & world.clean)
    out = {}
    for i, k, maps, gas, names in world.leaks(part):
        mask = draw(said.at(part, i, k)) & world.clean
        out.setdefault(k, []).append(compare(mask, maps, gas, names, old))
    return np.stack([np.concatenate(out[k]) for k in sorted(out)])


def pixels(world, said, part, away=True):
    """The logits of clean pixels and whether they have our gas; `away`: without the
    places that the network marks anyway, as in 16.2."""
    where = world.clean & ~(pieces(said.empty > 0) > 0) if away else world.clean
    z, m = [], []
    for i, k, _, gas, _ in world.leaks(part):
        z.append(said.at(part, i, k)[where])
        m.append(gas[where] > RULE["seen"])
    return np.concatenate(z).astype(float), np.concatenate(m)


def cooled(z, m):
    """The slope and the shift of the logits that make the answers most likely."""
    wrong = lambda w: np.mean(np.logaddexp(0, w[0] * z + w[1]) - m * (w[0] * z + w[1]))
    return minimize(wrong, [1.0, 0.0], method="Nelder-Mead").x


def reliability(p, m, edges):
    """What was said and what was true, in groups of probabilities; and the mean gap."""
    at = np.clip(np.digitize(p, edges) - 1, 0, len(edges) - 2)
    n = np.bincount(at, None, len(edges) - 1)
    some = n > 0
    said, was = (np.bincount(at, v, len(edges) - 1)[some] / n[some] for v in (p, m))
    return dict(said=said.tolist(), was=was.tolist(), count=n[some].tolist(),
                gap=float((n[some] * abs(said - was)).sum() / n.sum()))  # fmt: skip


def best_cut(p):
    """The cut that gives the largest expected Dice, if the probabilities are honest:
    keep the k surest pixels, 2 sum(p of these) / (k + sum(p)). Returns the lowest
    probability that is kept, and that Dice."""
    p = np.sort(np.ravel(p))[::-1]
    dice = 2 * np.cumsum(p) / (np.arange(1, p.size + 1) + p.sum())
    k = int(dice.argmax())
    return float(p[k]), float(dice[k])


if __name__ == "__main__":
    c, world, said = CONFIG, World("desert"), Said(CONFIG["net"])
    lines = np.linspace(*c["lines"][:2], c["lines"][2])
    out = dict(rows={}, trust={})

    # 1. honest probabilities, learnt on the practice leaks
    z, m = pixels(world, said, "practice")
    slope, shift = cooled(z, m)
    z, m = pixels(world, said, "test")
    out["cooling"] = dict(slope=float(slope), shift=float(shift))
    out["trust"] = dict(
        before=reliability(expit(z), m, c["edges"]),
        after=reliability(expit(slope * z + shift), m, c["edges"]),
    )
    # the same with the places that the network marks without our leaks
    every, real = pixels(world, said, "test", away=False)
    out["trust_all"] = dict(
        before=reliability(expit(every), real, c["edges"]),
        after=reliability(expit(slope * every + shift), real, c["edges"]),
        away=int((pieces(said.empty > 0) > 0)[world.clean].sum()),
    )
    print("away", out["trust_all"]["away"])
    print("cooling", out["cooling"], "gap", [round(t["gap"], 4) for t in out["trust"].values()])
    for t in [*out["trust"].values(), out["trust_all"]["before"], out["trust_all"]["after"]]:
        print(np.round(t["said"], 2), np.round(t["was"], 2))

    # 2. lines
    def report(name, row, **more):
        s = summary(row)
        out["rows"][name] = dict(**more, **s)
        print(name, {k: np.round(v, 3) for k, v in more.items()}, s["half"] and round(s["half"]), np.round(s["all"], 2),
              "mass", np.round(np.array(s["mass"], float), 2))  # fmt: skip

    over = lambda z: (lambda v: v > z)
    empty_of = lambda draw: int(pieces(draw(said.empty) & world.clean).max())
    at_half = over(0.0)
    report("half", scored(world, said, at_half), line=0.5, false=empty_of(at_half))
    promise = line_of(lambda e, v: e > v, said.empty, world.clean, lines)
    report("promise", scored(world, said, over(promise)), line=float(expit(promise)), false=empty_of(over(promise)))
    # two lines: draw at one probability, keep a piece if its surest pixel is above another
    table = {}
    for p in c["low"]:
        low = float(logit(p))
        high = high_for(said.empty, low, world.clean, RULE["falses"])
        draw = lambda v, low=low, high=high: grown(np.where(world.clean, v, -99), low, high)
        table[p] = (draw, high, scored(world, said, draw, "practice")[..., 1].mean())
        print("low", p, "high", round(float(expit(high)), 5), "practice", table[p][2].round(3))
    low = max(table, key=lambda p: table[p][2])
    out["low"] = {str(p): dict(high=float(expit(t[1])), practice=float(t[2])) for p, t in table.items()}
    report("two lines", scored(world, said, table[low][0]), low=low, high=float(expit(table[low][1])), false=empty_of(table[low][0]))

    # 3. which number of a piece tells plumes from false pieces: the same pieces, ranked
    marks = dict(surest=lambda v: v.max(), mean=lambda v: v.mean(), size=lambda v: v.size, total=lambda v: expit(v).sum())
    z0 = float(logit(low))
    def ranks(v):
        names = pieces((v > z0) & world.clean)
        on = names > 0
        order = np.argsort(names[on], kind="stable")
        parts = np.split(v[on][order], np.cumsum(np.bincount(names[on])[1:])[:-1])
        return names, {n: np.array([0.0] + [float(f(p)) for p in parts if p.size]) for n, f in marks.items()}
    _, still = ranks(said.empty)
    cuts = {n: float(np.sort(v[1:])[::-1][RULE["falses"]]) if v.size > RULE["falses"] + 1 else 0.0 for n, v in still.items()}
    tables = {n: {} for n in marks}
    for i, k, maps, gas, names in world.leaks("test"):
        parts, v = ranks(said.at("test", i, k))
        for n in marks:
            mask = (v[n] > cuts[n])[parts] & (parts > 0)
            base = (still[n] > cuts[n])[_]
            tables[n].setdefault(k, []).append(compare(mask, maps, gas, names, pieces(base & (_ > 0))))
    for n, t in tables.items():
        report(f"piece {n}", np.stack([np.concatenate(t[k]) for k in sorted(t)]), cut=cuts[n])

    # 4. other trainings of the same network
    out["others"] = {}
    for other in [c["net"], *c["others"]]:
        o = Said(other)
        z = line_of(lambda e, v: e > v, o.empty, world.clean, lines)
        high = high_for(o.empty, z0, world.clean, RULE["falses"])
        two = summary(scored(world, o, lambda v: grown(np.where(world.clean, v, -99), z0, high)))
        one = summary(scored(world, o, over(z)))
        half = summary(scored(world, o, over(0.0)))
        out["others"][other] = dict(line=float(expit(z)), high=float(expit(high)), false=int(pieces((o.empty > 0) & world.clean).max()),
                                    one=one, two=two, half=half)
        print(other, out["others"][other]["false"], round(float(expit(z)), 5), round(one["half"]), np.round(one["all"], 2), round(two["half"]), np.round(two["all"], 2), np.round(half["all"], 2))

    # 5. the best cut of honest probabilities
    t = c["toy"]
    grid = np.linspace(0.02, 0.98, 49)
    best = []
    for q in grid:
        p = np.concatenate([np.ones(t["core"]), np.full(t["doubt"], q)])
        best.append(best_cut(p))
    p = np.concatenate([np.ones(t["core"]), np.full(t["doubt"], t["edge"])])
    size = np.arange(1, p.size + 1)
    out["toy"] = dict(grid=grid.tolist(), cut=[b[0] for b in best], dice=[b[1] for b in best],
                      curve=(2 * np.cumsum(p) / (size + p.sum())).tolist())  # fmt: skip
    leaks = []
    for i, k, _, gas, names in world.leaks("test"):
        p = expit(slope * said.at("test", i, k) + shift)
        truth = gas > RULE["seen"]
        for leak in range(1, names.max() + 1):
            # the plume and the ground around it, as if we knew where to look
            on = binary_dilation(names == leak, iterations=c["rim"]) & ((names == leak) | (names == 0)) & world.clean
            cut, dice = best_cut(p[on])
            got = p[on] >= cut
            real = lambda g: 2 * (g & truth[on]).sum() / (g.sum() + truth[on].sum())
            leaks.append((k, cut, dice, real(got), real(p[on] > 0.5)))
    leaks = np.array(leaks)
    out["cuts"] = [leaks[leaks[:, 0] == k, 1:].mean(0).tolist() for k in range(7)]
    print("cut, expected, real, at one half", np.round(out["cuts"], 2).tolist())

    # 6. what it says about the leaks that the figures of this chapter show
    out["shown"] = {}
    for i, k, _, _, names in world.leaks("test", c["shown"]):
        for name, (layout, leak) in SHOWN["leaks"].items():
            if layout == i:
                box = box_of(names == leak, SHOWN["side"])
                z = np.where(world.clean, said.at("test", i, k), -20)[box]
                out["shown"].setdefault(name, []).append(np.clip(z, -20, 20).round(1).tolist())
    save("network_masks", out)
