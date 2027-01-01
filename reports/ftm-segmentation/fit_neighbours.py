"""Tutorial 17.12: a mask whose pixels talk to their neighbours."""

import itertools
from concurrent.futures import ProcessPoolExecutor

import numpy as np
from fit_level_sets import overlap, touched
from fit_shown import CONFIG as SHOWN
from fit_shown import box_of
from neighbours import best_mask, reward, samples, worth
from worlds import CONFIG as RULE
from worlds import World, compare, judge, pieces, save, summary

from geobench.tutorials.settings import read_settings


CONFIG = read_settings(__file__)
FAR = -99.0  # the gain of a pixel that we leave out


def shift_for(gain, clean, beta):
    """The smallest price on a plume pixel, in nats, that leaves the promised number of
    pieces in the clean ground."""
    price = CONFIG["grid"][1]
    while price > CONFIG["grid"][0]:  # down, until there are too many
        less = price - CONFIG["grid"][2]
        if pieces(best_mask(gain - less, beta) & clean).max() > RULE["falses"]:
            break
        price = less
    return price


def one_price(beta):
    """The cut with the price that keeps the promise."""
    world = World("desert")
    gain = gain_of(world)
    price = shift_for(gain(world.empty), world.clean, beta)
    draw = lambda maps, z: best_mask(gain(maps) - z, beta)
    parts = {p: summary(judge(world, draw, price, p)) for p in ("practice", "test")}
    return dict(beta=beta, price=price, **parts)


def evidence(mask, gain):
    """The pieces of a mask, and what each one gains over empty ground, in nats."""
    parts = pieces(mask)
    return parts, np.bincount(parts.ravel(), gain.ravel()) * (np.arange(parts.max() + 1) > 0)


def by_evidence(beta):
    """A lower price, and then only the pieces with the most evidence."""
    world, out = World("desert"), []
    gain = gain_of(world)
    for price in CONFIG["low"]:
        parts, v = evidence(best_mask(gain(world.empty) - price, beta), gain(world.empty) - price)
        least = float(np.sort(v[1:])[::-1][RULE["falses"]]) if len(v) > RULE["falses"] + 1 else 0.0

        def draw(maps, least, price=price):
            g = gain(maps) - price
            parts, v = evidence(best_mask(g, beta), g)
            return (v > least)[parts]

        rows = {p: summary(judge(world, draw, least, p)) for p in ("practice", "test")}
        out.append(dict(beta=beta, price=price, least=least, **rows))
    return out


def gain_of(world):
    """What a pixel gains by being plume, in nats; far below nothing off clean ground."""
    return lambda maps: np.where(world.clean, reward(maps[0], *CONFIG["gas"]), FAR)


if __name__ == "__main__":
    c, world = CONFIG, World("desert")
    gain = gain_of(world)
    rng = np.random.default_rng(c["gibbs"]["seed"])
    for _ in range(10):  # the cut finds the best of all 4,096 masks of 3 by 4 pixels
        g, b = rng.normal(size=(3, 4)), rng.uniform(0, 1.5)
        every = (np.reshape(m, (3, 4)) > 0 for m in itertools.product([0, 1], repeat=12))
        assert abs(worth(best_mask(g, b), g, b) - max(worth(m, g, b) for m in every)) < 0.02

    # 1. how much agreement, with one price, and with a choice of pieces by their evidence
    with ProcessPoolExecutor(4) as pool:
        out = dict(rows=list(pool.map(one_price, c["prices"])))
        out["chosen"] = sum(pool.map(by_evidence, c["prices"]), [])
    for name in ("rows", "chosen"):
        for r in out[name]:
            t = r["test"]
            print(name, r["beta"], round(r["price"], 2), round(r.get("least", 0), 1), round(t["half"] or 0), np.round(t["all"], 2),
                  "practice", np.round(np.mean(r["practice"]["all"]), 3), "mass", np.round(np.array(t["mass"], float), 2))  # fmt: skip
        out[f"best_{name}"] = max(out[name], key=lambda r: np.mean(r["practice"]["all"]))
    best = {k: out["best_chosen"][k] for k in ("beta", "price", "least")}
    print(best)

    # 2. the Ising model: no map at all, only neighbours that agree
    i, rng = c["ising"], np.random.default_rng(c["ising"]["seed"])
    out["ising"] = []
    for beta in np.linspace(*i["betas"][:2], i["betas"][2]):
        start = rng.random((i["side"],) * 2) < 0.5
        draws = list(samples(np.zeros(start.shape), beta, i["sweeps"], rng, start))
        last = draws[i["sweeps"] // 2 :]
        alike = np.mean([(np.mean(m[1:] == m[:-1]) + np.mean(m[:, 1:] == m[:, :-1])) / 2 for m in last])
        lean = np.mean([abs(2 * m.mean() - 1) for m in last])
        out["ising"].append(dict(beta=float(beta), alike=float(alike), lean=float(lean), mask=draws[-1].astype(int).tolist()))
        print("ising", round(float(beta), 2), round(float(alike), 2), round(float(lean), 2))

    # 3. samples: is the chance of a pixel honest, and what does the gas do?
    g, rng = c["gibbs"], np.random.default_rng(c["gibbs"]["seed"])
    edges, out["honest"], out["spans"] = np.linspace(0, 1, g["groups"] + 1), {}, {}
    for beta, price in [(r["beta"], r["price"]) for r in out["rows"] if r["beta"] == g["weak"]] + [(best["beta"], best["price"])]:
        tally, spans = np.zeros((2, g["groups"])), {}
        for layout, k, maps, gas, names in world.leaks("test", g["sizes"]):
            if layout >= g["layouts"]:
                continue
            v, truth = gain(maps) - price, (gas > RULE["seen"]) & world.clean
            top = best_mask(v, beta)
            draws = np.stack(list(samples(v, beta, g["sweeps"], rng, top))[g["burn"] :])
            p = draws.mean(0)
            at = np.clip(np.digitize(p[world.clean], edges) - 1, 0, g["groups"] - 1)
            tally += [np.bincount(at, None, g["groups"]), np.bincount(at, truth[world.clean], g["groups"])]
            found = pieces(top)
            for leak in range(1, names.max() + 1):
                mine = (names == leak) & world.clean
                if not (top & mine & (found > 0)).any():
                    continue
                box = mine
                true = float(gas[mine & truth].sum())
                reads = (draws[:, box] * maps[0][box]).sum(1)
                size = draws[:, box].sum(1)
                t = (truth & mine).sum()
                iou = lambda m: overlap(touched(m, truth & mine), truth & mine)
                spans.setdefault(k, []).append((true, float(maps[0][mine & top].sum()), *np.quantile(reads, [0.05, 0.5, 0.95]), t, *np.quantile(size, [0.05, 0.5, 0.95]), iou(top), iou(p > 0.5)))
        out["honest"][beta] = dict(edges=edges.tolist(), count=tally[0].tolist(), true=tally[1].tolist())
        print("honest", beta, np.round(tally[1] / np.maximum(tally[0], 1), 2))
        out["spans"][beta] = {k: np.array(v).tolist() for k, v in spans.items()}
        for k, v in spans.items():
            v = np.array(v)
            print(k, len(v), "gas in the 90 % span", np.mean((v[:, 0] >= v[:, 2]) & (v[:, 0] <= v[:, 4])).round(2), "size in it", np.mean((v[:, 5] >= v[:, 6]) & (v[:, 5] <= v[:, 8])).round(2),
                  "median best/true gas", np.median(v[:, 1] / v[:, 0]).round(2), "sampled", np.median(v[:, 3] / v[:, 0]).round(2), "width", np.median((v[:, 4] - v[:, 2]) / v[:, 0]).round(2), "overlap", v[:, 9:].mean(0).round(2))  # fmt: skip

    # 4. one leak to look at
    layout, leak = SHOWN["leaks"]["split"]
    out["shown"] = {}
    for i, k, maps, gas, names in world.leaks("test", c["shown"]):
        if i != layout:
            continue
        box = box_of(names == leak, SHOWN["side"])
        beta, price = best["beta"], best["price"]
        v = gain(maps)[box] - price
        draws = list(samples(v, beta, g["sweeps"], rng, best_mask(v, beta)))[g["burn"] :]
        out["shown"][k] = dict(
            map=np.where(world.clean, maps[0], 0)[box].round(2).tolist(),
            truth=((gas > RULE["seen"]) & world.clean & (names == leak))[box].astype(int).tolist(),
            chance=np.mean(draws, 0).round(3).tolist(),
            draws=[m.astype(int).tolist() for m in draws[:: g["every"]]],
            masks={f"{b:g}": best_mask(gain(maps)[box] - shift, b).astype(int).tolist()
                   for b, shift in ((r["beta"], best["price"]) for r in out["rows"])},
        )  # fmt: skip
    save("neighbours", out)
