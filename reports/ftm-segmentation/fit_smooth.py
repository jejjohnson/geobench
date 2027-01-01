"""Tutorial 17.1: what smoothing does to the noise, to an edge and to the mask."""

import numpy as np
from smoothers import smooth
from worlds import CONFIG as RULE
from worlds import World, judge, line_for, robust, save, summary

from geobench.tutorials.settings import read_settings


CONFIG = read_settings(__file__)
AMOUNTS = dict(
    gaussian=CONFIG["widths"], median=CONFIG["sides"], variation=CONFIG["weights"]
)


def cut():
    """A block of gas and one bad pixel in noise, and what each smoother makes of it."""
    c = CONFIG["cut"]
    rng = np.random.default_rng(c["seed"])
    truth = np.zeros((c["rows"], c["length"]))
    truth[:, slice(*c["edge"])] = c["high"]
    seen = truth + rng.normal(size=truth.shape)
    middle = c["rows"] // 2
    seen[middle, c["spike"]] = c["tall"]
    return truth[middle], seen, middle


if __name__ == "__main__":
    world, c = World("desert"), CONFIG
    white = np.random.default_rng(c["seed"]).normal(size=world.shape)
    out = dict(ways={}, rates=None)
    for way, amounts in AMOUNTS.items():
        rows = []
        for much in amounts:
            if way == "variation" and not much:
                continue
            draw = lambda maps, line, way=way, much=much: (
                smooth(maps[0], way, much) > line
            )
            empty = smooth(world.empty[0], way, much)
            line = line_for(empty, world.clean, RULE["falses"])
            parts = {
                p: summary(judge(world, draw, line, p)) for p in ("practice", "test")
            }
            rows.append(
                dict(
                    much=much,
                    line=line,
                    noise=robust(empty[world.clean]),
                    white=float(smooth(white, way, much).std()),
                    spread=float(empty[world.clean].std()),
                )
                | parts
            )
            print(
                way, much, round(line, 2), round(rows[-1]["noise"], 3), round(rows[-1]["white"], 3),
                round(parts["test"]["half"]), np.round(parts["test"]["all"], 2),
                np.round(np.mean(parts["practice"]["all"]), 3),
            )  # fmt: skip
        out["ways"][way] = rows
    # the best of each on the practice leaks, by the overlap over all sizes
    best = {
        way: max(rows, key=lambda r: np.mean(r["practice"]["all"]))["much"]
        for way, rows in out["ways"].items()
    }
    out["best"] = best
    p = c["piece"]
    box = slice(*p["rows"]), slice(*p["columns"])
    for i, _, maps, gas, _ in world.leaks("test", [p["rate"]]):
        if i == p["layout"]:
            out["maps"] = dict(
                raw=maps[0][box], truth=gas[box], light=world.light[box]
            ) | {w: smooth(maps[0], w, m)[box] for w, m in best.items()}
            out["maps"] = {k: v.round(3).tolist() for k, v in out["maps"].items()}
    truth, seen, middle = cut()
    out["cut"] = dict(truth=truth.tolist(), seen=seen[middle].round(3).tolist()) | {
        w: {str(m): smooth(seen, w, m)[middle].round(3).tolist() for m in a if m}
        for w, a in AMOUNTS.items()
    }
    print(best)
    save("smooth", out)
