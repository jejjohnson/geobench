"""Tutorial 17.3: a high line to find a plume, and a low line to draw it."""

import numpy as np
from scipy.ndimage import label
from skimage.filters import apply_hysteresis_threshold
from smoothers import smooth
from worlds import CONFIG as RULE
from worlds import World, judge, pieces, save, summary

from geobench.tutorials.settings import read_settings


CONFIG = read_settings(__file__)


def grown(map_, low, high, least=CONFIG["seeds"]):
    """The pieces above `low` with at least `least` pixels above `high`."""
    names, count = label(map_ > low, np.ones((3, 3)))
    enough = np.bincount(names[map_ > high], minlength=count + 1) >= least
    enough[0] = False
    return enough[names]


def high_for(map_, low, clean, false):
    """The lowest high line that leaves at most so many pieces in the clean ground."""
    parts = pieces((map_ > low) & clean)
    tops = np.full(parts.max() + 1, -np.inf)
    np.maximum.at(tops, parts.ravel(), map_.ravel())
    tops = np.sort(tops[1:])[::-1]
    return float(max(tops[false], low)) if len(tops) > false else float(low)


if __name__ == "__main__":
    c, world = CONFIG, World("desert")
    calm = lambda maps: smooth(maps[0], "gaussian", c["width"])
    empty = calm(world.empty)
    a, b = grown(empty, 0.6, 1.4), apply_hysteresis_threshold(empty, 0.6, 1.4)
    out = dict(rows=[], ours=int(a.sum()), skimage=int(b.sum()))
    print("8 and 4 neighbours", out)
    for low in c["lows"]:
        high = high_for(empty, low, world.clean, RULE["falses"])
        draw = lambda maps, line, low=low: grown(np.where(world.clean, calm(maps), -9), low, line)
        parts = {p: judge(world, draw, high, p) for p in ("practice", "test")}
        rows = {p: summary(v) for p, v in parts.items()}
        # drawn pixels that are not plume, over the true pixels: how far it leaks
        t = parts["test"]
        over = [float(np.mean((k[:, 3] - k[:, 2] * k[:, 4])[k[:, 0] > 0] / k[k[:, 0] > 0, 4])) if k[:, 0].any() else None for k in t]
        out["rows"].append(dict(low=low, high=high, over=over) | rows)
        print(low, round(high, 2), round(rows["test"]["half"]), np.round(rows["test"]["all"], 2), np.round(np.mean(rows["practice"]["all"]), 3),
              "mass", np.round(np.array(rows["test"]["mass"], float), 2), "over", np.round(np.array(over, float), 2))
    f = c["flood"]
    rng = np.random.default_rng(f["seed"])
    lines = np.linspace(*f["lines"][:2], f["lines"][2])
    out["flood"] = dict(lines=lines.tolist())
    for name, width in dict(raw=0, calm=c["width"]).items():
        out["flood"][name] = {}
        for n in f["sizes"]:
            share = np.zeros((f["tries"], len(lines)))
            for i in range(f["tries"]):
                m = smooth(rng.normal(size=(n, n)), "gaussian", width)
                m /= m.std()
                for j, z in enumerate(lines):
                    names, _ = label(m > z, np.ones((3, 3)))
                    share[i, j] = np.bincount(names.ravel())[1:].max(initial=0) / n**2
            out["flood"][name][n] = share.mean(0).round(4).tolist()
        print(name, {n: [round(float(np.interp(z, lines, v)), 3) for z in (0, 0.1, 0.235, 0.4, 0.6, 1)] for n, v in out["flood"][name].items()})
    real = empty / np.std(empty[world.clean])
    out["flood"]["desert"] = [float(np.bincount(label((real > z) & world.clean, np.ones((3, 3)))[0].ravel())[1:].max() / world.clean.sum()) for z in lines]
    save("two_thresholds", out)
