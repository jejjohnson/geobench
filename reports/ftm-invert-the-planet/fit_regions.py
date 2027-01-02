"""The numbers of tutorial 33.1: the world in regions, and the closed answer. Writes
`fits/regions.json`."""

from dataclasses import replace

import numpy as np
from inverse import ends, invert, prior, responses, yearly
from trust import CONFIG as TRUST, alike, real, settled
from truth import known_world
from world import HERE, REGIONS, TG, field, month_sum, regions, save, sources, unknowns

from geobench.tutorials.runs import rms
from geobench.tutorials.settings import read_settings


CONFIG = read_settings(__file__)


def score(p, q):
    """Typical misses   [ppb], of the satellite and of the flasks."""
    left = p.y - p.h @ q
    return dict(sat=rms(left[p.sat]), flasks=rms(left[~p.sat]))


def table(p, q, cov):
    """The year by source: the maps, their sigma, the answer and its sigma   [Tg]."""
    a, before = yearly(p), prior().sum(1)
    return dict(
        prior=before,
        prior_sd=np.sqrt(np.diag(a @ p.b @ a.T)),
        found=before + a @ q,
        sd=np.sqrt(np.diag(a @ cov @ a.T)),
    )


def whole(p, q, cov, kinds=("rest", "wetlands")):
    """The same for the sum of the kinds over the world."""
    one = np.array([k in kinds for k, _ in unknowns()]) * 1.0
    a = one @ yearly(p)
    before = prior().sum(1) @ one
    return dict(
        prior=before,
        prior_sd=np.sqrt(a @ p.b @ a),
        found=before + a @ q,
        sd=np.sqrt(a @ cov @ a),
    )


def lumped(p, groups):
    """The same problem with fewer knobs: every source of a group goes up and down
    together, in the shape and the seasons of the maps. Returns the problem and the way
    back to all sources."""
    size = len(unknowns()) * 12
    amount = prior().ravel()
    side = np.zeros((p.h.shape[1], len(groups) + p.h.shape[1] - size))
    for g, members in enumerate(groups):
        for n in members:
            side[n * 12 : n * 12 + 12, g] = amount[n * 12 : n * 12 + 12]
    side[size:, len(groups) :] = np.eye(p.h.shape[1] - size)
    back = np.linalg.pinv(side)
    return replace(p, h=p.h @ side, b=back @ p.b @ back.T), side


def groupings():
    jobs = unknowns()
    north = [n for n, (_, i) in enumerate(jobs) if REGIONS[i] not in SOUTH]
    return {
        "one": [list(range(len(jobs)))],
        "halves": [north, [n for n in range(len(jobs)) if n not in north]],
        "kinds": [[n for n, j in enumerate(jobs) if j[0] == k] for k in KINDS],
        "regions": [
            [n for n, j in enumerate(jobs) if j[1] == i] for i in range(len(REGIONS))
        ],
        "sources": [[n] for n in range(len(jobs))],
    }


KINDS = ("rest", "wetlands")
SOUTH = ("tropical_america", "south_america", "tropical_africa", "southern_africa",
         "southeast_asia", "australia")  # fmt: skip


def main():
    runs = responses()
    p = real(runs)
    q, cov = invert(p)
    jobs = unknowns()
    out = dict(
        sources=[[k, REGIONS[i]] for k, i in jobs],
        map=regions(),
        sizes=dict(looks=int(p.sat.sum()), flasks=int((~p.sat).sum()), unknown=len(q)),
    )
    # a Tg of January on its way
    at = [jobs.index((k, REGIONS.index(r))) * 12 for k, r in CONFIG["puffs"]]
    column = runs["column"][at]
    out["puffs"] = dict(names=CONFIG["puffs"], maps=column)
    out["reach"] = dict(  # in ppb for a Tg, at the best seen place and as a mean
        top=np.abs(column).max((2, 3)), burden=runs["burden"][at]
    )
    # a world that we know
    w = known_world(runs, p)
    known = replace(p, y=w["y"])
    kq, kcov = invert(known)
    out["known"] = dict(
        **table(known, kq, kcov),
        truth=prior().sum(1) + w["q"].sum(1),
        whole=whole(known, kq, kcov),
        whole_truth=prior().sum() + w["q"].sum(),
    )
    # worlds drawn from the beliefs: how often does a 90 % range hold the truth?
    rng = np.random.default_rng(CONFIG["seed"])
    root, a = np.linalg.cholesky(p.b + 1e-12 * np.eye(len(q))), yearly(p)
    sd, held = out["known"]["sd"], []
    gain = cov @ (p.h.T / p.r)
    for _ in range(CONFIG["worlds"]):
        true = root @ rng.standard_normal(len(q))
        said = gain @ (p.h @ true + rng.standard_normal(len(p.y)) * np.sqrt(p.r))
        held.append(np.abs(a @ (said - true)) < 1.645 * sd)
    out["held"] = float(np.mean(held))
    # the real year
    out["real"] = dict(
        **table(p, q, cov),
        whole=whole(p, q, cov),
        rest=whole(p, q, cov, ("rest",)),
        wetlands=whole(p, q, cov, ("wetlands",)),
        offsets=settled(runs, p)["offsets"],
        offsets_sd=np.sqrt(np.diag(cov))[ends(p)[1]],
    )
    none = np.zeros(len(q))
    none[len(jobs) * 12 :] = q[len(jobs) * 12 :]  # only first air and offsets
    out["misses"] = dict(
        maps=score(p, np.zeros(len(q))), air=score(p, none), fit=score(p, q)
    )
    out["errors"] = dict(
        sat=rms(np.sqrt(p.r[p.sat] / TRUST["crowd"])),
        flasks=np.median(np.sqrt(p.r[~p.sat] / TRUST["months"])),
    )
    fit = p.y - p.h @ q
    out["alike"] = alike(p, fit)
    out["cost"] = dict(
        data=float(np.sum(fit**2 / p.r)),
        prior=float(q @ np.linalg.solve(p.b, q)),
        freedom=float(len(q) - np.trace(np.linalg.solve(p.b, cov))),
    )
    # each eye alone, judged by the other
    out["alone"] = {}
    for name, mine in dict(sat=p.sat, flasks=~p.sat).items():
        one = p.take(mine)
        oq, ocov = invert(one)
        out["alone"][name] = dict(
            **table(one, oq, ocov), whole=whole(one, oq, ocov), misses=score(p, oq)
        )
    # how much trust?
    out["trust"] = []
    for crowd in CONFIG["try"]:
        t = real(runs, crowd)
        tq, tcov = invert(t)
        sq, _ = invert(t.take(t.sat))
        out["trust"].append(
            dict(
                crowd=crowd,
                whole=whole(t, tq, tcov),
                flasks=score(t, sq)["flasks"],
                prior=float(tq @ np.linalg.solve(t.b, tq)),
                freedom=float(len(tq) - np.trace(np.linalg.solve(t.b, tcov))),
            )
        )
    # what the answer for one source is made of, and which answers hang together
    kernel = np.eye(len(q)) - cov @ np.linalg.inv(p.b)
    size = prior()
    spread = np.zeros((len(q), len(jobs)))
    for n in range(len(jobs)):
        spread[n * 12 : n * 12 + 12, n] = size[n] / size[n].sum()
    out["kernel"] = (
        a @ kernel @ spread
    )  # (answer, truth), for a Tg spread over the year
    c = a @ cov @ a.T
    d = np.sqrt(np.diag(c))
    out["together"] = c / d / d[:, None]
    # too few knobs
    out["lumped"] = {}
    for name, groups in groupings().items():
        few, side = lumped(known, groups)
        fq, fcov = invert(few)
        up = side @ fq
        out["lumped"][name] = dict(
            knobs=len(groups),
            found=prior().sum(1) + a @ up,
            whole=whole(known, up, side @ fcov @ side.T),
            misses=score(known, up),
        )
        few, side = lumped(p, groups)
        fq, fcov = invert(few)
        out["lumped"][name]["real"] = whole(p, side @ fq, side @ fcov @ side.T)
        out["lumped"][name]["real_misses"] = score(p, side @ fq)
    # another group's year, from flasks alone, soils and all
    theirs = np.load(HERE / "data/others.npz")["every"].sum(0) / TG
    usual = sum(v.sum(0) for v in sources().values())
    small = usual.sum() - prior().sum()  # what no region has a knob for
    soils = month_sum(field("soils")).sum(0)
    inside = [regions() == i for i in range(len(REGIONS))]
    mine = lambda v: [
        sum(x for x, (_, i) in zip(v, jobs, strict=True) if i == n) - soils[here].sum()
        for n, here in enumerate(inside)
    ]
    net = np.array([[i == n for _, i in jobs] for n in range(len(REGIONS))]) @ a
    out["others"] = dict(
        words=REGIONS,
        theirs=[theirs[here].sum() for here in inside],
        found=mine(out["real"]["found"]),
        prior=mine(out["real"]["prior"]),
        sd=np.sqrt(np.diag(net @ cov @ net.T)),
        prior_sd=np.sqrt(np.diag(net @ p.b @ net.T)),
        whole=[theirs.sum(), out["real"]["whole"]["found"] + small - soils.sum()],
        small=small,
    )
    for name in ("found", "prior"):
        gap = np.subtract(out["others"][name], out["others"]["theirs"])
        out["others"][name + "_off"] = rms(gap)
    save("regions", out)
    return out


if __name__ == "__main__":
    print(f"wrote {HERE / 'fits/regions.json'}: {len(main())} parts")
