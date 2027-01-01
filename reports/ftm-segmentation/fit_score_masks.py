"""Tutorial 17.11: five ways to draw in a city, scored in several ways."""

import numpy as np
from fit_two_thresholds import grown, high_for
from logits import Said
from scipy.special import expit
from scipy.stats import spearmanr
from scores import overlaps, rates, report
from smoothers import smooth
from worlds import CONFIG as RULE
from worlds import RATES, World, compare, line_for, pieces, save, summary
from xrops.metrics import mask_iou_matrix

from geobench.tutorials.settings import read_settings


CONFIG = read_settings(__file__)


def drawings(world, said):
    """A way to draw by its name: a function of the three maps and the logits."""
    c, clean, false = CONFIG, world.clean, RULE["falses"]
    kept = lambda m: np.where(clean, m, -99)
    views = dict(
        raw=lambda maps, z: kept(maps[0]),
        calm=lambda maps, z: kept(smooth(maps[0], "gaussian", c["width"])),
        flat=lambda maps, z: kept(smooth(maps[0], "variation", c["flat"][0])),
        net=lambda maps, z: kept(z),
    )
    still = {n: v(world.empty, said.empty) for n, v in views.items()}
    line = {n: line_for(still[n], clean, false) for n in ("raw", "calm", "net")}
    two = dict(calm=c["two"][0], flat=c["flat"][1])
    high = {n: high_for(still[n], low, clean, false) for n, low in two.items()}
    print("one line", line, "two lines", high)
    one = lambda n: lambda maps, z: views[n](maps, z) > line[n]
    both = lambda n: lambda maps, z: grown(views[n](maps, z), two[n], high[n])
    return {
        "one line, no blur": one("raw"),
        "blur, one line": one("calm"),
        "blur, two lines": both("calm"),
        "total variation, two lines": both("flat"),
        "network": one("net"),
    }


if __name__ == "__main__":
    c, world = CONFIG, World("city")
    said = Said(c["net"])
    ways = drawings(world, said)
    old = {n: pieces(draw(world.empty, said.empty)) for n, draw in ways.items()}
    perfect = {}  # what the map reads under the true mask, over the true gas
    sums = {n: np.zeros((len(RATES), len(c["match"]), 4)) for n in ways}
    dots = {n: np.zeros((len(RATES), 3)) for n in ways}  # pixels: both, drawn, true
    leaks, shown = {n: {} for n in ways}, {}
    for i, k, maps, gas, names in world.leaks("test"):
        truth = np.where((gas > RULE["seen"]) & world.clean, names, 0)
        real = np.unique(truth, return_inverse=True)[1].reshape(truth.shape)
        count = names.max() + 1
        read, have = (np.bincount(where.ravel(), v.ravel(), count)[1:] for where, v in ((truth, maps[0]), (names, gas)))
        perfect.setdefault(k, []).append(read / have)
        for n, draw in ways.items():
            mask = draw(maps, said.at("test", i, k))
            drawn = pieces(mask)
            sums[n][k] += [report(real, drawn, m) for m in c["match"]]
            on, t = drawn > 0, truth > 0
            dots[n][k] += (on & t).sum(), on.sum(), t.sum()
            leaks[n].setdefault(k, []).append(compare(mask, maps, gas, names, old[n]))
            if i == 0 and k in (2, 3, 4):
                shown.setdefault(k, dict(truth=real.tolist()))[n] = drawn.tolist()
        if i == 0 and k == 3:  # ours is the library's
            some = np.arange(1, real.max() + 1)[:, None, None] == real
            other = np.arange(1, drawn.max() + 1)[:, None, None] == drawn
            assert np.allclose(mask_iou_matrix(other, some).T, overlaps(real, drawn))
    out = dict(rows={}, shifts=[], shown=shown)
    out["perfect"] = [float(np.median(np.concatenate(perfect[k]))) for k in range(len(RATES))]
    every = np.all([np.stack([np.concatenate(leaks[n][k]) for k in range(len(RATES))])[..., 0] > 0 for n in ways], 0)
    out["every"] = every.mean(1).tolist()  # the leaks that all five found
    print("the true mask reads", np.round(out["perfect"], 2), "found by all", np.round(out["every"], 2))
    for n in ways:
        table = np.stack([np.concatenate(leaks[n][k]) for k in range(len(RATES))])
        both, drawn, true = dots[n].T
        s = summary(table)
        found = table[..., 0] > 0
        out["rows"][n] = dict(
            false=int(old[n].max()),
            pixels=(both / (drawn + true - both)).tolist(),
            all_pixels=float(both.sum() / (drawn + true - both).sum()),
            by={str(m): [rates(x) for x in sums[n][:, j]] for j, m in enumerate(c["match"])},
            whole={str(m): rates(sums[n][:, j].sum(0)) for j, m in enumerate(c["match"])},
            mass_off=[float(np.median(abs(t[f, 5] - 1))) if f.sum() > 4 else None for t, f in zip(table, found, strict=True)],
            same_off=[float(np.median(abs(t[f, 5] - 1))) if f.sum() > 4 else None for t, f in zip(table, every, strict=True)],
            **s,
        )
        r = out["rows"][n]
        print(n, "| half", s["half"] and round(s["half"]), "| pixels", round(r["all_pixels"], 2), "| mean overlap", np.round(s["all"], 2), round(np.mean(s["all"]), 3),
              "|", {m: {a: round(float(b), 2) for a, b in v.items()} for m, v in r["whole"].items()}, "| mass off", np.round(np.array(r["mass_off"], float), 2))  # fmt: skip

    # overlap against the error of the gas, leak by leak
    best = np.concatenate([np.concatenate(v) for v in leaks["network"].values()])
    sizes = np.repeat(np.arange(len(RATES)), [sum(len(x) for x in v) for v in leaks["network"].values()])
    on = best[:, 0] > 0
    out["dots"] = dict(size=sizes[on].tolist(), overlap=best[on, 1].round(3).tolist(), mass=best[on, 5].round(3).tolist(), caught=best[on, 2].round(3).tolist())
    out["rank"] = float(spearmanr(best[on, 1], -abs(best[on, 5] - 1)).statistic)
    # once against the true gas, and once against what the masks of this size read typically
    out["ranks"] = {}
    for k in range(2, len(RATES)):
        at = on & (sizes == k)
        rank = lambda aim, at=at: float(spearmanr(best[at, 1], -abs(best[at, 5] - aim)).statistic)
        out["ranks"][k] = dict(true=rank(1.0), typical=rank(np.median(best[at, 5])))
    print("rank of overlap against the gas", round(out["rank"], 2), out["ranks"])
    for n, r in out["rows"].items():
        print(n, "mass off, the same leaks", np.round(np.array(r["same_off"], float), 2))

    # the true mask, moved by some pixels
    for k in range(len(RATES)):
        row = []
        for d in c["shifts"]:
            v = []
            for _, _, _, gas, names in world.leaks("test", [k]):
                truth = np.where(gas > RULE["seen"], names, 0)
                v.append(np.diag(overlaps(truth, np.roll(truth, d, 1)))[np.bincount(truth.ravel(), None, names.max() + 1)[1:] > 0])
            row.append(float(np.concatenate(v).mean()))
        size = np.median([n for _, _, _, gas, names in world.leaks("test", [k]) for n in np.bincount(names[gas > RULE["seen"]])[1:] if n])
        out["shifts"].append(dict(pixels=float(size), overlap=row))
        print("shift", round(RATES[k]), size, np.round(row, 2))
    save("score_masks", out)
