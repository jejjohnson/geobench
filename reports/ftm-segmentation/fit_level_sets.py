"""Tutorial 17.7: an edge that moves until inside and outside differ most, and that
costs something for each pixel of its length."""

from concurrent.futures import ProcessPoolExecutor

import numpy as np
from fit_two_thresholds import grown, high_for
from geoops.segment import ChanVese
from scipy.ndimage import distance_transform_edt, label
from skimage.segmentation import chan_vese
from smoothers import smooth
from worlds import CONFIG as RULE
from worlds import World, judge, save, summary

from geobench.tutorials.settings import read_settings


CONFIG = read_settings(__file__)


def side_of_gas(on, map_):
    """Chan and Vese don't say which side is the plume: the one with more gas."""
    if on.all() or not on.any():
        return np.zeros_like(on)
    return on if map_[on].mean() > map_[~on].mean() else ~on


def moved(map_, start, length, steps=CONFIG["steps"]):
    """Where the front stands that starts at the edge of a mask."""
    away = distance_transform_edt(start) - distance_transform_edt(~start)
    on = chan_vese(
        map_.astype(float),
        mu=length,
        init_level_set=away / np.abs(away).max(),
        max_num_iter=steps,
        tol=1e-4,
    )
    return side_of_gas(on, map_)


def touched(mask, truth):
    """The pieces of a mask that touch the plume."""
    names, _ = label(mask, np.ones((3, 3)))
    return np.isin(names, np.setdiff1d(names[truth], [0]))


def overlap(a, b):
    return float((a & b).sum() / max((a | b).sum(), 1))


def square(truth, side):
    r, q = np.argwhere(truth).mean(0).astype(int)
    a, b = (int(np.clip(v - side // 2, 0, n - side)) for v, n in zip((r, q), truth.shape, strict=True))
    return slice(a, a + side), slice(b, b + side)


def whole(on, box, shape):
    """A mask of one box as a mask of the scene, with nothing outside the box."""
    out = np.zeros(shape, bool)
    out[box] = on
    return out


def fronts(part):
    """The overlap of each front with the truth, and of the two lines, by size."""
    c, world, tally = CONFIG, World("desert"), {}
    for _, k, maps, gas, names in world.leaks(part, c["rates"]):
        calm = smooth(maps[0], "gaussian", c["width"])
        ours = grown(np.where(world.clean, calm, -9), *c["lines"])
        for leak in range(1, min(names.max(), c["leaks"]) + 1):
            truth = (names == leak) & (gas > RULE["seen"])
            add = lambda way, v, k=k: tally.setdefault(way, {}).setdefault(k, []).append(v)
            for side in c["sides"]:
                box = square(truth, side)
                m = calm[box]
                on = np.asarray(ChanVese(max_num_iter=c["steps"])(m)) > 0
                add(f"checkerboard {side}", overlap(whole(touched(side_of_gas(on, m), truth[box]), box, truth.shape), truth))
            start = touched(ours, truth)
            if not start.any():  # a missed leak counts as no overlap
                for way in ("two lines", *(f"front {length:g}" for length in c["lengths"])):
                    add(way, 0.0)
                continue
            on, more = np.argwhere(start), c["margin"]
            low, high = np.maximum(on.min(0) - more, 0), on.max(0) + more + 1
            box = slice(low[0], high[0]), slice(low[1], high[1])
            add("two lines", overlap(start, truth))
            for length in c["lengths"]:
                front = touched(moved(calm[box], start[box], length), truth[box])
                add(f"front {length:g}", overlap(whole(front, box, truth.shape), truth))
    return {w: [float(np.mean(v[k])) for k in c["rates"]] for w, v in tally.items()}


def flat(weight):
    """Total variation, then two lines: the exact answer to the question of the front
    with a price on its length."""
    c, world, out = CONFIG["flat"], World("desert"), []
    empty = smooth(world.empty[0], "variation", weight)
    maps_of = {}  # a map is smoothed once for all the low lines

    def calm(maps):
        key = float(np.abs(maps[0]).sum())
        if key not in maps_of:
            maps_of[key] = np.where(world.clean, smooth(maps[0], "variation", weight), -9)
        return maps_of[key]

    for part in ("practice", "test"):
        for low in c["lows"]:
            high = high_for(empty, low, world.clean, RULE["falses"])
            rows = judge(world, lambda maps, line: grown(calm(maps), low, line), high, part)
            out.append(dict(part=part, weight=weight, low=low, high=high) | summary(rows))
        maps_of.clear()
    return out


if __name__ == "__main__":
    c = CONFIG
    with ProcessPoolExecutor(4) as pool:
        both = [pool.submit(fronts, p) for p in ("practice", "test")]
        many = [pool.submit(flat, w) for w in c["flat"]["weights"]]
        out = dict(zip(("practice", "test"), [b.result() for b in both], strict=True))
        out["flat"] = sum((m.result() for m in many), [])
    for p in ("practice", "test"):
        for w, v in out[p].items():
            print(p, w, np.round(v, 2), round(np.mean(v), 3))
    for r in out["flat"]:
        print(r["part"], r["weight"], r["low"], round(r["high"], 2), round(r["half"]), np.round(r["all"], 2), round(np.mean(r["all"]), 3))
    best = max((r for r in out["flat"] if r["part"] == "practice"), key=lambda r: np.mean(r["all"]))
    out["best"] = dict(weight=best["weight"], low=best["low"], high=best["high"])
    print(out["best"])
    f, world = c["front"], World("desert")
    out["shown"] = []
    for i, _, maps, gas, names in world.leaks("test", [f["rate"]]):
        if i != f["layout"]:
            continue
        for leak in f["leaks"]:
            truth = (names == leak) & (gas > RULE["seen"])
            box = square(truth, f["side"])
            m = smooth(maps[0], "gaussian", c["width"])[box]
            r, q = np.unravel_index(np.where(truth[box], m, -9).argmax(), m.shape)
            rows, columns = np.indices(m.shape)
            disc = np.hypot(rows - r, columns - q) <= f["radius"]
            steps = {n: {str(s): (moved(m, disc, n, s) if s else disc).astype(int).tolist() for s in f["keep"]} for n in f["lengths"]}
            out["shown"].append(dict(map=m.round(2).tolist(), truth=truth[box].astype(int).tolist(), steps=steps))
    save("level_sets", out)
