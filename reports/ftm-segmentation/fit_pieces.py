"""Tutorial 17.4: from pixels to pieces: how small, how near, and which of two."""

import numpy as np
from fit_two_thresholds import grown, high_for
from geoops.measure import label_components
from geoops.segment import mask_nms
from plumax.geo import PlumeMask
from scipy.ndimage import binary_dilation, label
from smoothers import smooth
from worlds import CONFIG as RULE
from worlds import World, compare, judge, pieces, save, summary

from geobench.tutorials.settings import read_settings


CONFIG = read_settings(__file__)


def smallest(mask, least, connectivity=8):
    return label_components(mask, connectivity=connectivity, min_area_px=int(least))


def joined(names, gap):
    """Pieces that are at most `gap` pixels apart get one number."""
    if not gap:
        return names
    near = np.ones((3, 3))
    wide = binary_dilation(names > 0, near, iterations=gap // 2)  # half the gap each
    groups, _ = label(wide, near)
    return np.where(names > 0, groups, 0)


if __name__ == "__main__":
    c, world = CONFIG, World("desert")
    calm = lambda maps: np.where(world.clean, smooth(maps[0], "gaussian", c["width"]), -9)
    raw = lambda maps: np.where(world.clean, maps[0], -9)
    grid = np.arange(*c["grid"])
    out = dict(areas=[], merge=[])
    for source, map_ in dict(raw=raw, calm=calm).items():
        empty = map_(world.empty)
        for joint in (4, 8):
            for least in c["areas"]:
                # down from a high line, until there are too many pieces
                line = grid[-1]
                for z in grid[::-1]:
                    if smallest(empty > z, least, joint).max() > RULE["falses"]:
                        break
                    line = z
                rows = []
                for _, k, maps, gas, names in world.leaks("test"):
                    parts = smallest(map_(maps) > line, least, joint)
                    rows.append((k, compare(parts > 0, maps, gas, names, smallest(empty > line, least, joint), labels=parts)))
                table = np.stack([np.concatenate([r for q, r in rows if q == k]) for k in range(7)])
                s = summary(table)
                out["areas"].append(dict(source=source, joint=joint, least=least, line=float(line), **s))
                print(source, joint, least, round(line, 2), round(s["half"]), [round(v) for v in s["likely"]], np.round(s["all"], 2))
    empty = calm(world.empty)
    assert (PlumeMask(threshold=1.4, min_area_px=5)(np.where(world.clean, empty, np.nan)) == (smallest(empty > 1.4, 5) > 0)).all()

    # how many pieces a leak falls into, and what joining near ones does
    m = c["merge"]
    line = next(r["line"] for r in out["areas"] if (r["source"], r["joint"], r["least"]) == ("calm", 8, m["line"]))
    for gap in m["gaps"]:
        broken, strangers, rows, extra = [], [], [], []
        for _, k, maps, gas, names in world.leaks("test"):
            truth = np.where(gas > RULE["seen"], names, 0)
            small = smallest(calm(maps) > line, 1)
            parts = joined(small, gap)
            size = np.bincount(parts.ravel())
            size[0] = 0
            parts = np.where(size[parts] >= m["least"], parts, 0)
            for leak in range(1, names.max() + 1):
                mine = np.setdiff1d(parts[truth == leak], [0])
                if mine.size:
                    broken.append((k, mine.size))
            # groups that hold two leaks
            for g in np.setdiff1d(parts, [0]):
                strangers.append((k, np.setdiff1d(truth[parts == g], [0]).size > 1))
            rows.append((k, compare(parts > 0, maps, gas, names, None, labels=parts)))
            extra.append((k, sum(1 for g in np.setdiff1d(parts, [0]) if not (truth[parts == g] > 0).any())))
        b, t, e = map(np.array, (broken, strangers, extra))
        base = joined(smallest(empty > line, 1), gap)
        size = np.bincount(base.ravel()); size[0] = 0
        by = lambda a: [float(a[a[:, 0] == k, 1].mean()) if (a[:, 0] == k).any() else None for k in range(7)]
        table = np.stack([np.concatenate([r for q, r in rows if q == k]) for k in range(7)])
        s = summary(table)
        out["merge"].append(dict(gap=gap, pieces=by(b), two=by(t), false=int((size >= m["least"]).sum()), extra=by(e), **s))
        print("gap", gap, "false", out["merge"][-1]["false"], "pieces", np.round(np.array(by(b), float), 2), "two", np.round(np.array(by(t), float), 3), "extra", by(e), round(s["half"]), np.round(s["all"], 2))

    # three blurs, three sets of candidates, many of them twice
    q = c["scales"]
    lines = {w: None for w in q["widths"]}
    for w in lines:
        e = np.where(world.clean, smooth(world.empty[0], "gaussian", w), -9)
        z = grid[-1]
        for v in grid[::-1]:
            if pieces(e > v).max() > RULE["falses"]: break
            z = v
        lines[w] = z
    counts, rows = [], []
    for _, k, maps, gas, names in world.leaks("test", q["rates"]):
        truth = np.where(gas > RULE["seen"], names, 0)
        masks, sure = [], []
        for w, z in lines.items():
            s = np.where(world.clean, smooth(maps[0], "gaussian", w), -9)
            parts = pieces(s > z)
            for g in range(1, parts.max() + 1):
                on = parts == g
                masks.append(on); sure.append(float(s[on].max() / z))
        kept = mask_nms(np.stack(masks), np.array(sure), q["same"], 1)
        found = np.setdiff1d(truth[np.any(masks, 0)], [0]).size
        counts.append((k, found, len(masks), len(np.setdiff1d(kept, [0]))))
    counts = np.array(counts)
    out["scales"] = {k: counts[counts[:, 0] == k, 1:].sum(0).tolist() for k in q["rates"]}
    print("found, candidates, kept", out["scales"], lines)
    save("pieces", out)
