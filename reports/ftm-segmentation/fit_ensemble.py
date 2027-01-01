"""Tutorial 17.13: eight networks, and what their disagreement is worth."""

import numpy as np
from fit_network_masks import cooled, reliability
from fit_shown import CONFIG as SHOWN
from fit_shown import box_of
from fit_two_thresholds import grown, high_for
from logits import Said
from scipy.special import expit, logit
from scipy.stats import spearmanr
from worlds import CONFIG as RULE
from worlds import World, compare, line_of, pieces, save, summary

from geobench.tutorials.settings import read_settings


CONFIG = read_settings(__file__)


if __name__ == "__main__":
    c, world = CONFIG, World("desert")
    many, rng = len(c["nets"]), np.random.default_rng(c["seed"])
    nets = [Said(n) for n in c["nets"]]
    clean, low = world.clean, float(logit(c["low"]))
    still = np.stack([expit(n.empty) for n in nets])

    # which networks are asked together: each alone, pairs, ..., all
    teams = {1: [[i] for i in range(many)], many: [list(range(many))]}
    for size in c["teams"]:
        teams[size] = [sorted(rng.choice(many, size, False).tolist()) for _ in range(c["draws"])]

    def lines(team):
        p = logit(np.clip(still[team].mean(0), 1e-7, 1 - 1e-7))
        grid = np.linspace(*c["lines"])
        return p, line_of(lambda e, v: e > v, p, clean, grid), high_for(p, low, clean, RULE["falses"])

    asked = [(size, team, *lines(team)) for size, group in teams.items() for team in group]
    rows = {i: {} for i in range(len(asked))}
    halves = {i: {} for i in range(len(asked))}
    # 17.9 leaves out the places that its network marks without a leak; here those that any of them or the mean marks
    marked = np.any([pieces(s > 0.5) > 0 for s in (*still, still.mean(0))], 0)
    where = clean & ~marked
    said, was, leaks, all_in = {1: [], many: []}, [], [], []
    shown = {}
    for i, k, maps, gas, names in world.leaks("test"):
        p = expit(np.stack([n.at("test", i, k) for n in nets]))
        for a, (_, team, old, line, high) in enumerate(asked):
            z = logit(np.clip(p[team].mean(0), 1e-7, 1 - 1e-7))
            z = np.where(clean, z, -99)
            rows[a].setdefault(k, []).append(compare(z > line, maps, gas, names, pieces((old > line) & clean)))
            halves[a].setdefault(k, []).append(compare(grown(z, low, high), maps, gas, names, pieces(grown(np.where(clean, old, -99), low, high))))
        truth = gas > RULE["seen"]
        said[1].append(p[0][clean])
        said[many].append(p.mean(0)[clean])
        was.append(truth[clean])
        all_in.append(where[clean])
        # the gas in each network's mask, leak by leak, and the truth
        mean = p.mean(0)
        found = pieces((mean > c["cut"]) & clean)
        drawn = [pieces((q > c["cut"]) & clean) for q in p]
        for leak in range(1, names.max() + 1):
            on = np.isin(found, np.setdiff1d(found[(names == leak) & truth], [0]))
            if not on.any():
                continue
            own = names == leak
            # the whole pieces that touch the plume, also where they reach beyond it
            mine = [np.isin(d, np.setdiff1d(d[own & truth], [0])) for d in drawn]
            reads = [float(maps[0][m].sum()) for m in mine]
            size = [int(m.sum()) for m in mine]
            under = float(maps[0][own & truth].sum())  # what the map reads under the true mask
            leaks.append((k, float(gas[own].sum()), *np.quantile(reads, [0, 0.5, 1]), np.std(size) / max(np.mean(size), 1),
                          (on & own & truth).sum() / max((on | (own & truth)).sum(), 1), under))  # fmt: skip
        layout, leak = SHOWN["leaks"]["split"]
        if i == layout and k in (1, 2, 3):
            box = box_of(names == leak, SHOWN["side"])
            shown[k] = dict(map=np.where(clean, maps[0], 0)[box].round(2).tolist(), truth=(truth & (names == leak))[box].astype(int).tolist(),
                            members=[q[box].round(3).tolist() for q in p])  # fmt: skip

    out = dict(teams=[], trust={}, shown=shown, nets=c["nets"])
    for a, (size, team, _, line, high) in enumerate(asked):
        one, two = (summary(np.stack([np.concatenate(r[a][k]) for k in range(7)])) for r in (rows, halves))
        out["teams"].append(dict(size=size, team=team, line=float(expit(line)), high=float(expit(high)), one=one, two=two))
    for size in teams:
        t = [r for r in out["teams"] if r["size"] == size]
        for way in ("one", "two"):
            h = [r[way]["half"] or np.nan for r in t]
            print(size, way, len(t), "half", np.round(np.sort(h)), "overlap", np.round(np.mean([r[way]["all"] for r in t], 0), 2), round(np.mean([np.mean(r[way]["all"]) for r in t]), 3))
    was, all_in = np.concatenate(was), np.concatenate(all_in)
    out["trust_all"] = {n: reliability(np.concatenate(s), was, c["edges"]) for n, s in said.items()}  # no place left out
    print("nothing left out", {n: np.round(t["was"], 2) for n, t in out["trust_all"].items()})
    was = was[all_in]
    for size in (1, many):
        p = np.concatenate(said[size])[all_in]
        out["trust"][size] = reliability(p, was, c["edges"])
        out["trust"][size]["score"] = float(np.mean((p - was) ** 2) / np.mean(was) / (1 - np.mean(was)))
        t = out["trust"][size]
        print("trust", size, round(t["gap"], 4), "Brier, relative", round(t["score"], 3), np.round(t["said"], 2), np.round(t["was"], 2))

    # where they agree, are they right? by how many of the networks say plume
    votes = {n: np.zeros(2) for n in range(many + 1)}
    for i, k, maps, gas, names in world.leaks("test"):
        n = sum((m.at("test", i, k) > 0).astype(int) for m in nets)[where]
        t = (gas > RULE["seen"])[where]
        for v in votes:
            votes[v] += (n == v).sum(), t[n == v].sum()
    out["votes"] = {v: [float(a), float(b / max(a, 1))] for v, (a, b) in votes.items()}
    print("votes", {v: round(b, 3) for v, (a, b) in out["votes"].items()})

    v = np.array(leaks)
    out["mass"] = {}
    for k in range(7):
        w = v[v[:, 0] == k]
        if len(w) < 5:
            continue
        inside = (w[:, 1] >= w[:, 2]) & (w[:, 1] <= w[:, 4])
        out["mass"][k] = dict(count=len(w), inside=float(inside.mean()), width=float(np.median((w[:, 4] - w[:, 2]) / w[:, 1])), best=float(np.median(w[:, 3] / w[:, 1])),
                              perfect=float(np.median(w[:, 7] / w[:, 1])), under=float(((w[:, 7] >= w[:, 2]) & (w[:, 7] <= w[:, 4])).mean()),
                              rank=float(spearmanr(w[:, 5], w[:, 6]).statistic))  # fmt: skip
        print("mass", k, out["mass"][k])
    out["rank"] = float(spearmanr(v[:, 5], v[:, 6]).statistic)
    print("spread of the sizes against overlap, rank", round(out["rank"], 2))
    save("ensemble", out)
