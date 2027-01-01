"""Tutorial 17.14: a smooth field under the map, and the region above a level."""

import numpy as np
from excursion import Field, binned, matern, region
from fit_shown import CONFIG as SHOWN
from fit_shown import box_of
from scipy.ndimage import binary_dilation
from scipy.stats import norm
from worlds import CONFIG as RULE
from worlds import World, save

from geobench.tutorials.settings import read_settings


CONFIG = read_settings(__file__)


def squares(world, part, sizes, layouts):
    """A square around each leak that is clean: the map, the gas in it, its size."""
    c = CONFIG
    for i, k, maps, gas, names in world.leaks(part, sizes):
        if i >= layouts:
            continue
        for leak in range(1, names.max() + 1):
            box = box_of(names == leak, c["side"])
            if world.clean[box].mean() > c["clean"]:
                yield k, np.where(world.clean, maps[0], 0)[box], gas[box], (i, leak)


if __name__ == "__main__":
    c, world = CONFIG, World("desert")
    rng, side = np.random.default_rng(c["seed"]), (c["side"],) * 2

    # the noise of each wave, from empty squares
    empty, powers = np.where(world.clean, world.empty[0], 0), []
    while len(powers) < c["empty"]:
        r, q = (rng.integers(0, n - c["side"] + 1) for n in world.shape)
        box = slice(r, r + c["side"]), slice(q, q + c["side"])
        if world.clean[box].mean() > c["clean"]:
            powers.append(binned(empty[box], c["rings"]))
    noise = np.mean(powers, 0)
    print("noise of long and short waves", noise[0, 0].round(2), noise[c["side"] // 2, c["side"] // 2].round(2))

    # the strength and the length of the field, by size of leak: the most likely on practice
    out, best = dict(settings={}, rows=[]), {}
    for k in c["sizes"]:
        maps = [m for _, m, _, _ in squares(world, "practice", [k], RULE["layouts"]["practice"])]
        score = {(s, e): np.mean([Field(m, matern(side, s, e), noise).log_likelihood(m) for m in maps]) for s in c["spreads"] for e in c["lengths"]}
        best[k] = max(score, key=score.get)
        out["settings"][k] = dict(sd=best[k][0], ell=best[k][1], squares=len(maps))
    print("field", out["settings"])

    # the regions on the test leaks: are they really above the level?
    for k in c["sizes"]:
        signal, tally, mass = matern(side, *best[k]), {}, []
        for _, map_, gas, who in squares(world, "test", [k], c["layouts"]):
            field = Field(map_, signal, noise)
            draws = np.stack(list(field.samples(rng, c["draws"])))
            there = gas > RULE["seen"]  # the gas of each draw where the plume really is
            mass.append(np.quantile(draws[:, there].sum(1), [0.05, 0.5, 0.95]) / gas[there].sum())
            for level in c["levels"]:
                together = region(draws, field.mean, field.sd, level)
                alone = norm.cdf((field.mean - level) / field.sd)
                true = gas > level
                near = binary_dilation(true, np.ones((3, 3)), iterations=c["slack"])
                for p in c["sure"]:
                    for name, chance in dict(together=together, alone=alone).items():
                        on = chance >= p
                        tally.setdefault((level, p, name), []).append((on.sum(), (on & true).sum(), true.sum(), not (on & ~true).any(), not (on & ~near).any()))
        mass = np.array(mass)
        out["settings"][k] |= dict(mass=float(np.median(mass[:, 1])), covers=float(((mass[:, 0] <= 1) & (mass[:, 2] >= 1)).mean()))
        print(out["settings"][k])
        for (level, p, name), v in tally.items():
            v = np.array(v, float)
            some = v[:, 0] > 0
            out["rows"].append(dict(size=k, level=level, sure=p, rule=name, squares=len(v), pixels=float(v[:, 0].mean()), true=float(v[:, 2].mean()),
                                    right=float(v[:, 1].sum() / max(v[:, 0].sum(), 1)), all_right=float(v[:, 3].mean()), nearly=float(v[:, 4].mean()), some=float(some.mean()), caught=float(v[:, 1].sum() / v[:, 2].sum())))  # fmt: skip
            r = out["rows"][-1]
            print({n: round(x, 2) if isinstance(x, float) else x for n, x in r.items()})

    # the same when the truth is a field of this kind: then the promise has to hold
    k = c["sizes"][2]
    signal, kept = matern(side, *best[k]), {}
    for _ in range(c["tries"]):
        draw = lambda p: np.fft.ifft2(np.sqrt(p) * np.fft.fft2(rng.normal(size=side))).real
        truth = draw(signal)
        field = Field(truth + draw(noise), signal, noise)
        draws = np.stack(list(field.samples(rng, c["draws"])))
        level = c["levels"][0]
        for name, chance in dict(together=region(draws, field.mean, field.sd, level), alone=norm.cdf((field.mean - level) / field.sd)).items():
            for p in c["sure"]:
                on = chance >= p
                kept.setdefault((name, p), []).append((not (on & (truth <= level)).any(), on.sum()))
    out["own"] = [dict(rule=n, sure=p, all_right=float(np.mean([a for a, _ in v])), pixels=float(np.mean([b for _, b in v])), empty=float(np.mean([b == 0 for _, b in v]))) for (n, p), v in kept.items()]
    print(*out["own"], sep="\n")

    out["shown"] = {}
    for name in c["shown"]:
        layout, leak = SHOWN["leaks"][name]
        for i, k, maps, gas, names in world.leaks("test", c["sizes"]):
            if i != layout:
                continue
            box = box_of(names == leak, c["side"])
            map_ = np.where(world.clean, maps[0], 0)[box]
            field = Field(map_, matern(side, *best[k]), noise)
            draws = np.stack(list(field.samples(rng, c["draws"])))
            short = lambda a: np.asarray(a, float).round(3).tolist()
            out["shown"].setdefault(name, {})[k] = dict(
                map=short(map_), gas=short(gas[box]), mean=short(field.mean), sd=field.sd, draws=[short(d) for d in draws[:3]],
                together={str(z): short(region(draws, field.mean, field.sd, z)) for z in c["levels"]},
            )  # fmt: skip
    save("excursion", out)
