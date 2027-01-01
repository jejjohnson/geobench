"""Tutorial 17.6: two plumes in one mask, and how a flood tells them apart."""

import numpy as np
from fields import CONFIG as FIELD
from fields import one_leak, put
from fit_two_thresholds import grown
from geoops.segment import Watershed
from scipy.ndimage import label
from skimage.morphology import h_maxima
from smoothers import smooth
from worlds import CONFIG as RULE
from worlds import World, begin, look, pieces, save

from geobench.tutorials.settings import read_settings


CONFIG = read_settings(__file__)
TOUCH = np.ones((3, 3))
WAYS = (
    "touching pixels",
    *(f"flood, peaks {h:g}" for h in CONFIG["chosen"]),
    "flood, sources",
)


def peaks(map_, mask, high):
    """A number for each peak of the map that stands `high` above the pass to a higher
    one, inside the mask."""
    top = h_maxima(np.where(mask, map_, map_.min()).astype("float64"), high)
    return label((top > 0) & mask, TOUCH)[0]


def flood(map_, mask, markers):
    """The basins of the map upside down, one for each marker."""
    return Watershed(connectivity=8)(-map_, markers.astype("int32"), mask)


def marked(shape, sources, around=CONFIG["marker"]):
    out = np.zeros(shape, int)
    for k, (r, c) in enumerate(sources, 1):
        r, c = int(round(r)), int(round(c))
        out[max(r - around, 0) : r + around + 1, max(c - around, 0) : c + around + 1] = k
    return out


def split(parts, a, b, mask):
    """Two plumes' gas maps against a drawing: whether the two fall into two
    parts, the share of the pixels that lie with their own plume, and the gas."""
    some = mask & (a + b > RULE["seen"])
    first = a > b
    if not some.any():
        return None
    sizes = lambda on: np.bincount(parts[on], minlength=parts.max() + 1)
    x, y = sizes(some & first), sizes(some & ~first)
    x[0] = y[0] = 0
    mine = x > y
    right = (x[mine].sum() + y[~mine].sum()) / max(some.sum(), 1)
    two = bool(x.sum() and y.sum() and mine.any() and (y > x).any())
    return two, float(right), mine, int((x + y >= RULE["touch"]).sum())


def fields(scene, c):
    """The fields of pairs, one after the other: the two rates, how far the two sources
    are apart, the copy, the pairs, the gas of the first and the second leaks, whose
    ground it is, the three maps and the noise."""
    rng, half = np.random.default_rng(c["seed"]), (FIELD["reach"] - 1) / 2
    for rates in c["rates"]:
        for apart in c["apart"]:

            def make(rng, rates=rates, apart=apart):
                # the same wind for both: one shape, moved
                gas, _ = one_leak(scene, rng)
                way = rng.uniform(0, 2 * np.pi)
                step = np.round(apart * np.array([np.sin(way), np.cos(way)])).astype(int)
                wide = np.pad(gas, apart)
                at = np.array([half + apart, half + apart])
                return [(rates[0] * wide, at), (rates[1] * np.roll(wide, step, (0, 1)), at + step)]

            for copy in range(c["copies"]):
                groups = put(scene, rng, c["pairs"], make)
                gas = np.zeros((2, *scene.shape))
                names = np.zeros(scene.shape, int)
                for k, pair in enumerate(groups, 1):
                    for j, (place, g, _) in enumerate(pair):
                        gas[j][place] += g
                        names[place][g > 0] = k
                maps, noise = look(scene.ln + scene.darker(gas.sum(0)), scene)
                yield rates, apart, copy, groups, gas / noise, names, maps


def judged(parts, gas, names, mask, scores, count):
    """For each pair: told apart, the share of the pixels with their own plume, the error
    of the first leak's share of the gas, and whether there are exactly two parts."""
    rows = []
    for k in range(1, count + 1):
        on = names == k
        a, b = (np.where(on, x, 0) for x in gas)
        got = split(parts, a, b, mask & on)
        if got is None:
            rows.append((0, np.nan, np.nan, 0))
            continue
        two, right, mine, many = got
        reads = np.bincount(parts.ravel(), scores.ravel(), len(mine))
        reads[0] = 0
        here = np.bincount(parts[on & mask], minlength=len(mine)) > 0
        first, second = reads[mine & here].sum(), reads[~mine & here].sum()
        true = a.sum() / (a + b).sum()
        rows.append((two, right, abs(first / max(first + second, 1e-9) - true), many == 2))
    return rows


def told(rows):
    v = np.array(rows, float)
    return dict(two=float(v[:, 0].mean()), right=float(np.nanmean(v[:, 1])), share=float(np.nanmedian(v[:, 2])), exact=float(v[:, 3].mean()), count=len(v))  # fmt: skip


def corner(place, shape, side):
    """The square of a side around the middle of a place, kept on the map."""
    at = [int(np.clip((s.start + s.stop) // 2 - side // 2, 0, n - side)) for s, n in zip(place, shape, strict=True)]
    return at, tuple(slice(a, a + side) for a in at)


def cut_up(leaks):
    """How many parts plumes fall into, and how many stay whole, a list for each size."""
    return dict(pieces=[float(np.mean(v)) for v in leaks], whole=[float(np.mean(np.array(v) == 1)) for v in leaks])


if __name__ == "__main__":
    c, (scene, empty, _) = CONFIG, begin("desert")
    low, high = c["lines"]
    out, tally = dict(rows=[], shown={}), {}
    for rates, apart, copy, groups, gas, names, maps in fields(scene, c):
        m = smooth(maps[0], "gaussian", c["width"])
        mask = grown(np.where(scene.clean, m, -9), low, high)
        sources = [s for pair in groups for _, _, s in pair]
        ways = {
            "touching pixels": pieces(mask),
            **{f"flood, peaks {h:g}": flood(m, mask, peaks(m, mask, h)) for h in c["chosen"]},
            "flood, sources": flood(m, mask, marked(mask.shape, sources) * mask),
        }
        group = tally.setdefault((*rates, apart), {w: [] for w in WAYS})
        for w, parts in ways.items():
            group[w] += judged(parts, gas, names, mask, maps[0], len(groups))
        if copy == 0 and rates == c["rates"][0]:
            (r, q), box = corner(groups[1][0][0], scene.shape, c["side"])
            out["shown"][apart] = dict(map=m[box].round(2).tolist(), a=gas[0][box].round(2).tolist(), b=gas[1][box].round(2).tolist(),
                sources=[[float(s[0] - r), float(s[1] - q)] for _, _, s in groups[1]], **{w: p[box].astype(int).tolist() for w, p in ways.items()})  # fmt: skip
    for (*rates, apart), ways in tally.items():
        out["rows"].append(dict(rates=rates, apart=apart, ways={w: told(v) for w, v in ways.items()}))
        print(rates, apart, {w: [round(x, 2) for x in v.values()] for w, v in out["rows"][-1]["ways"].items()})
    # into how many pieces a flood cuts one plume, by the height that a peak needs
    world, out["cuts"] = World("desert"), []
    for tall in c["hills"]:
        n = {k: [] for k in c["cuts"]}
        for i, k, maps, gas, names in world.leaks("practice", c["cuts"]):
            m = smooth(maps[0], "gaussian", c["width"])
            mask = grown(np.where(world.clean, m, -9), low, high)
            parts = flood(m, mask, peaks(m, mask, tall))
            truth = np.where(gas > RULE["seen"], names, 0)
            for leak in range(1, names.max() + 1):
                found = np.setdiff1d(parts[truth == leak], [0]).size
                if found: n[k].append(found)
        out["cuts"].append(dict(tall=tall, **cut_up(n.values())))
        print(tall, np.round(out["cuts"][-1]["pieces"], 2), np.round(out["cuts"][-1]["whole"], 2))
    save("touching", out)
