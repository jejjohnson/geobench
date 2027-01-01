"""Tutorial 17.2: one line for a whole map, chosen in four ways."""

import numpy as np
from plumax.geo import PlumeMask
from smoothers import smooth
from worlds import CONFIG as RULE
from worlds import RATES, World, judge, line_for, pieces, robust, save, summary

from geoops.segment import otsu_threshold
from geobench.tutorials.settings import read_settings


CONFIG = read_settings(__file__)


def marks(map_, threshold, clean):
    """`PlumeMask` on the clean ground."""
    least = RULE["touch"]
    seen = np.where(clean, map_, np.nan)
    return PlumeMask(threshold=threshold, min_area_px=least)(seen)


if __name__ == "__main__":
    c, world = CONFIG, World("desert")
    calm = lambda maps: smooth(maps[0], "gaussian", c["width"])
    empty = calm(world.empty)
    noise = robust(empty[world.clean])
    promise = line_for(empty, world.clean, RULE["falses"])
    mirror = lambda m: line_for(-m, world.clean, RULE["falses"])
    ways = dict(
        promise=lambda m: promise,
        fixed=lambda m: c["fixed"] * noise,
        otsu=lambda m: "otsu",
        mirror=mirror,
        **{f"top {100 - p:g} %": lambda m, p=p: f"percentile:{p}" for p in c["percentiles"]},
    )  # fmt: skip
    out = dict(noise=noise, promise=promise, ways={})
    for name, way in ways.items():
        draw = lambda maps, line, way=way: marks(m := calm(maps), way(m), world.clean)
        base = draw(world.empty, None)
        row = dict(
            empty=dict(pieces=int(pieces(base).max()), pixels=int(base.sum())),
            line=float(
                np.min(empty[base]) if base.any() else np.nan
            ),
            **summary(judge(world, draw, None, base=base)),
        )
        # with leaks: pixels drawn, true ones among them, pieces that touch no leak
        full = []
        for _, k, maps, gas, names in world.leaks("test"):
            m, truth = draw(maps, None), (gas > RULE["seen"]) & world.clean
            p = pieces(m)
            full.append(
                (k, m.sum(), (m & truth).sum(), truth.sum(),
                 p.max() - np.setdiff1d(p[names > 0], [0]).size)
            )  # fmt: skip
        full = np.array(full)
        row["full"] = [full[full[:, 0] == k, 1:].mean(0).tolist() for k in range(len(RATES))]
        out["ways"][name] = row
        print(name, row["empty"], round(row["line"], 2), row["half"] and round(row["half"]), np.round(row["all"], 2), np.round(row["full"][4]))

    # upside down without knowing where the published plumes are
    everywhere = np.ones_like(world.clean)
    out["turned_all"] = line_for(-empty, everywhere, RULE["falses"])
    print("upside down, the whole scene", out["turned_all"])

    # false pieces and overlap against the line
    lines = np.linspace(*c["lines"][:2], c["lines"][2])
    at = [judge(world, lambda maps, z: calm(maps) > z, z)[..., 1].mean(1) for z in lines[::4]]
    out["lines"] = dict(
        lines=lines.tolist(),
        false=[int(pieces((empty > z) & world.clean).max()) for z in lines],
        turned=[int(pieces((-empty > z) & world.clean).max()) for z in lines],
        coarse=lines[::4].tolist(),
        overlap=np.array(at).T.tolist(),
    )
    print("best line by size", lines[::4][np.array(at).argmax(0)], np.array(at).max(0).round(2))

    # what Otsu sees in a square around a plume
    squares = {s: [] for s in c["sides"]}
    for _, k, maps, gas, names in world.leaks("test", [c["crops"]]):
        m, truth = calm(maps), gas > RULE["seen"]
        for leak in range(1, names.max() + 1):
            r, q = np.argwhere(truth & (names == leak)).mean(0).astype(int)
            for s in squares:
                a, b = (int(np.clip(v - s // 2, 0, n - s)) for v, n in zip((r, q), m.shape, strict=True))
                box = slice(a, a + s), slice(b, b + s)
                z = otsu_threshold(m[box])
                on, t = m[box] > z, truth[box]
                same = m[box] > c["same"]  # one line for all squares
                squares[s].append((t.mean(), z, (on & t).sum() / (on | t).sum(), (same & t).sum() / (same | t).sum(), t.sum() / (truth & (names == leak)).sum()))
    out["squares"] = [dict(side=s) | dict(zip(("share", "line", "overlap", "same", "holds"), np.mean(v, 0).tolist(), strict=True)) for s, v in squares.items()]
    for s in out["squares"]: print({k: round(v, 3) for k, v in s.items()})

    t = c["two"]
    rng = np.random.default_rng(t["seed"])
    out["two"] = []
    for apart in t["apart"]:
        row = []
        for share in t["shares"]:
            on = rng.random(t["count"]) < share
            v = rng.normal(size=t["count"]) + apart * on
            z = otsu_threshold(v)
            row.append((z, float((v[~on] > z).mean())))
        out["two"].append(row)
        print(apart, np.round(row, 2).tolist())
    edges = np.linspace(*c["bins"][:2], c["bins"][2])
    _, _, maps, gas, _ = next(world.leaks("test", [c["crops"]]))
    m, truth = calm(maps), gas > RULE["seen"]
    out["bars"] = dict(edges=edges.tolist()) | {
        n: np.histogram(m[w & world.clean], edges)[0].tolist() for n, w in dict(ground=~truth, plume=truth).items()
    }
    save("one_threshold", out)
