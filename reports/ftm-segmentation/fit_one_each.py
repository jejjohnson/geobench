"""Tutorial 17.10: a network that gives each plume a mask of its own, on the pairs of
17.6."""

from concurrent.futures import ProcessPoolExecutor
from itertools import product
from multiprocessing import get_context

import numpy as np
from crowd import follow, plumes, read, restore, targets
from fit_touching import CONFIG as PAIRS
from fit_touching import corner, fields, flood, judged, marked, peaks, told
from fit_two_thresholds import grown
from smoothers import smooth
from worlds import CONFIG as RULE
from worlds import World, begin, compare, line_of, pieces, save, summary

from geobench.tutorials.settings import read_settings


CONFIG = read_settings(__file__)


def parts_of(each, gas, names):
    """For each leak of which something was drawn: into how many parts of enough pixels
    it falls, and whether another leak has as many in one of them."""
    truth, least, out = np.where(gas > RULE["seen"], names, 0), RULE["touch"], []
    shared = np.zeros((names.max() + 1, each.max() + 1), int)
    np.add.at(shared, (truth.ravel(), each.ravel()), 1)
    large = shared[1:, 1:] >= least
    for mine in large:
        if mine.any():
            out.append((mine.sum(), large[:, mine].sum() > mine.sum()))
    return out


def single(rows):
    """Of `parts_of`'s rows: how many plumes are cut, and how many share a part."""
    v = np.array(rows, float)
    return dict(cut=float((v[:, 0] > 1).mean()), shared=float(v[:, 1].mean()), count=len(v))


def calm_mask(maps, clean):
    """The blurred map and the mask of 17.6."""
    m = smooth(maps[0], "gaussian", PAIRS["width"])
    return m, grown(np.where(clean, m, -9), *PAIRS["lines"])


def true_steps(gas, groups, mask):
    """What a perfect network would say about the pixels of a mask, and the source that
    each of these belongs to, (2, pixels)."""
    first = gas[0] >= gas[1]
    name, sources = np.zeros(mask.shape, int), []
    for k, pair in enumerate(groups):
        for j, (place, g, source) in enumerate(pair):
            mine = (gas[j] > 0) & (first if j == 0 else ~first)
            name[place] = np.where((g > 0) & mine[place], 2 * k + j + 1, name[place])
            sources.append(source)
    t = targets(name, np.array(sources, float))
    return np.stack([np.where(mask & (name > 0), 9.0, -9.0), t[1], t[2]]), np.array(sources, float)[name[mask & (name > 0)] - 1].T


def simple():
    """The flood of 17.6, with one height for its peaks or with known sources."""
    scene, _, _ = begin("desert")
    tally, clean = {}, scene.clean
    for rates, apart, _, groups, gas, names, maps in fields(scene, PAIRS):
        m, mask = calm_mask(maps, clean)
        sources = [s for pair in groups for _, _, s in pair]
        ways = {f"flood, peaks {h:g}": flood(m, mask, peaks(m, mask, h)) for h in PAIRS["chosen"]}
        ways["flood, sources"] = flood(m, mask, marked(mask.shape, sources) * mask)
        for w, parts in ways.items():
            tally.setdefault((*rates, apart), {}).setdefault(w, []).extend(judged(parts, gas, names, mask, maps[0], len(groups)))
    alone = {}
    for _, k, maps, gas, names in World("desert").leaks("test", CONFIG["cuts"]):
        m, mask = calm_mask(maps, clean)
        for h in PAIRS["chosen"]:
            alone.setdefault(f"flood, peaks {h:g}", {}).setdefault(k, []).extend(parts_of(flood(m, mask, peaks(m, mask, h)), gas, names))
    return dict(tally=tally, alone=alone)


def network(seed):
    """Everything about one training."""
    c, (scene, _, _), net = CONFIG, begin("desert"), restore(f"crowd_{seed}")
    clean, world = scene.clean, World("desert")
    each = lambda v, best, end=None: plumes(v, clean, c["line"], *best, end)[0]
    own = lambda v: (v[0] > c["line"]) & clean

    # how many pixels an end needs, and how smooth the steps should be: pairs and single plumes that aren't used again
    fair = {t: dict(pairs=[], single=[]) for t in product(c["pulls"], c["borrows"])}
    for _, _, _, groups, gas, names, maps in fields(scene, {**PAIRS, "seed": c["practice"]["seed"], "copies": c["practice"]["copies"]}):
        v = read(net, maps)
        for t, f in fair.items():
            f["pairs"] += [r[0] for r in judged(each(v, t), gas, names, own(v), maps[0], len(groups))]
    for _, _, maps, gas, names in world.leaks("practice", c["practice"]["sizes"]):
        v = read(net, maps)
        for t, f in fair.items():
            f["single"] += [many == 1 for many, _ in parts_of(each(v, t), gas, names)]
    fair = {t: {k: float(np.mean(x)) for k, x in f.items()} for t, f in fair.items()}
    best = max(fair, key=lambda t: sum(fair[t].values()))

    tally, shown, off = {}, {}, {}
    for rates, apart, copy, groups, gas, names, maps in fields(scene, PAIRS):
        v, n = read(net, maps), len(groups)
        mask = own(v)
        perfect, home = true_steps(gas, groups, mask)
        ways = {
            f"touching, network {seed}": pieces(mask),
            f"network {seed}": each(v, best),
            f"true steps {seed}": each(perfect, best),
            f"at the source {seed}": each(perfect, best, home),
        }
        for w, parts in ways.items():
            tally.setdefault((*rates, apart), {}).setdefault(w, []).extend(judged(parts, gas, names, mask, maps[0], n))
        # which share of the pixels ends near its own source, with the network's steps and the true ones
        on = perfect[0] > 0
        near = [float((np.hypot(*(follow(x, on, best[1]) - home)) < c["home"]).mean()) for x in (v, perfect)]
        off.setdefault((*rates, apart), []).append(near)
        if seed == c["seeds"][0] and copy == 0 and rates == PAIRS["rates"][0]:
            (r, q), box = corner(groups[1][0][0], scene.shape, PAIRS["side"])
            shown[apart] = dict(
                map=maps[0][box].round(2).tolist(), a=gas[0][box].round(2).tolist(), b=gas[1][box].round(2).tolist(),
                sources=[[float(s[0] - r), float(s[1] - q)] for _, _, s in groups[1]],
                mask=mask[box].astype(int).tolist(), down=v[1][box].round(2).tolist(), right=v[2][box].round(2).tolist(),
                plumes=ways[f"network {seed}"][box].tolist(), perfect=ways[f"true steps {seed}"][box].tolist(),
            )  # fmt: skip

    # alone: how well it finds and draws, and into how many parts it cuts one plume
    still = read(net, world.empty)
    strict = line_of(lambda m, v: m > v, still[0], clean, np.linspace(*c["lines"][:2], c["lines"][2]))
    old, rows, alone = pieces((still[0] > strict) & clean), {}, {}
    for _, k, maps, gas, names in world.leaks("test"):
        v = read(net, maps)
        rows.setdefault(k, []).append(compare((v[0] > strict) & clean, maps, gas, names, old))
        if k in c["cuts"]:
            alone.setdefault(k, []).extend(parts_of(each(v, best), gas, names))
    sizes = summary(np.stack([np.concatenate(rows[k]) for k in sorted(rows)]))
    return dict(tally=tally, alone={f"network {seed}": alone}, fair=[dict(pull=p, borrow=b, **v) for (p, b), v in fair.items()], best=best, shown=shown, sizes=sizes, home=[dict(rates=k[:2], apart=k[2], near=np.mean(v, 0).tolist()) for k, v in off.items()])


if __name__ == "__main__":
    c = CONFIG
    # new processes, since JAX hangs in copies of this one
    with ProcessPoolExecutor(len(c["seeds"]) + 1, get_context("spawn")) as pool:
        first, nets = pool.submit(simple), list(pool.map(network, c["seeds"]))
        every = [first.result(), *nets]
    out = dict(rows=[], cuts={}, shown=nets[0]["shown"], **{k: dict(zip(c["seeds"], [n[k] for n in nets], strict=True)) for k in ("fair", "best", "sizes", "home")})
    for key in every[0]["tally"]:
        ways = {w: told(v) for e in every for w, v in e["tally"][key].items()}
        out["rows"].append(dict(rates=key[:2], apart=key[2], ways=ways))
        print(key, {w: [round(v["two"], 2), round(v["exact"], 2), round(v["share"], 2)] for w, v in ways.items()})
    for e in every:
        for w, by in e["alone"].items():
            out["cuts"][w] = {k: single(v) for k, v in by.items()}
            print(w, {k: [round(x, 2) for x in v.values()] for k, v in out["cuts"][w].items()})
    for s, n in zip(c["seeds"], nets, strict=True):
        print(s, "pull, borrow", n["best"], n["fair"], "near home: network, true steps", [(r["rates"], r["apart"], np.round(r["near"], 2)) for r in n["home"]], round(n["sizes"]["half"]), np.round(n["sizes"]["all"], 2))
    save("one_each", out)
