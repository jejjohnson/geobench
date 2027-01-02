"""The numbers of tutorial 33.3: a crowd of worlds in place of a covariance. Writes
`fits/local_filter.json`."""

from dataclasses import replace

import numpy as np
from beliefs import far
from fit_regions import score, table
from inverse import ends, invert, prior, responses, unknowns, yearly
from run_filter import CONFIG as RUN, taper
from trust import real
from truth import known_world
from world import COLUMNS, HERE, REGIONS, ROWS, regions, save, sources

from geobench.tutorials.ensembles import member_weights
from geobench.tutorials.globe import on_globe
from geobench.tutorials.runs import rms
from geobench.tutorials.settings import read_settings


CONFIG = read_settings(__file__)


def middles():
    """The middle of each unknown source, weighted with what comes out   (source, 2)."""
    xyz = np.moveaxis(on_globe(*np.meshgrid(ROWS, COLUMNS, indexing="ij")), -1, 0)
    out = []
    for kind, i in unknowns():
        v = (xyz * sources()[kind].sum(0) * (regions() == i)).sum((1, 2))
        v = v / np.linalg.norm(v)
        out.append([np.rad2deg(np.arcsin(v[2])), np.rad2deg(np.arctan2(v[1], v[0]))])
    return np.array(out)


def places(p):
    """Latitude and longitude of each reading."""
    e = np.load(HERE / "fits/eyes.npz")
    at = dict(zip(e["flask_site"], e["flask_lon"], strict=True))
    lon = [
        COLUMNS[int(s) % 72] if sat else at[s]
        for s, sat in zip(p.site, p.sat, strict=True)
    ]
    return np.stack([p.lat, lon], 1)


def crowd_answer(rng, p, root, count, reach):
    """All readings at once, source by source: each source looks at the readings around
    it. The first air and the offsets are taken as settled."""
    size = len(reach) * 12
    members = rng.standard_normal((count, size)) @ root.T
    members -= members.mean(0)
    shared = members @ p.h[:, :size].T
    found, spread = np.zeros(size), np.zeros((count, size))
    for n, r in enumerate(reach):
        some, here = r > 1e-3, slice(n * 12, n * 12 + 12)
        mix, turn = member_weights(shared[:, some], p.y[None, some], r[some] / p.r[some])
        found[here] = mix[:, 0] @ members[:, here]
        spread[:, here] = turn @ members[:, here]
    return found, spread


def main():
    runs, jobs = responses(), unknowns()
    p, size = real(runs), len(jobs) * 12
    w = known_world(runs, p)
    truth = w["q"].sum(1)
    # the sweep knows the first air and the offsets, so that only the crowd is judged
    known = replace(p, y=w["y"] - p.h[:, size:] @ w["some"])
    sure = replace(known, h=known.h[:, :size], b=known.b[:size, :size])
    a = yearly(p)[:, :size]
    best, cov = invert(sure)
    root = np.linalg.cholesky(sure.b + 1e-12 * np.eye(size))
    apart = far(middles(), places(p))
    out = dict(
        sources=[[k, REGIONS[i]] for k, i in jobs], middles=middles(), map=regions()
    )
    exact = a @ best
    out["exact"] = dict(
        miss=rms(exact - truth),
        claim=rms(np.sqrt(np.diag(a @ cov @ a.T))),
        maps=rms(truth),
    )
    out["sweep"] = []
    for radius in CONFIG["radius"]:
        reach = taper(apart / radius) if radius else np.ones_like(apart)
        for count in CONFIG["members"]:
            rng = np.random.default_rng(CONFIG["seed"])
            got = [
                crowd_answer(rng, sure, root, count, reach)
                for _ in range(CONFIG["repeats"])
            ]
            year = np.array([a @ f for f, _ in got])
            claim = np.array([(s @ a.T).std(0, ddof=1) for _, s in got])
            out["sweep"].append(
                dict(
                    radius=radius,
                    members=count,
                    miss=rms(year - truth),
                    claim=rms(claim),
                    off=rms(year - exact),
                    example=year[0],
                )
            )
    out["example"] = dict(truth=truth, exact=exact, prior=prior().sum(1))

    # how long to wait
    out["lag"] = []
    month = p.month
    for lag in CONFIG["lags"]:
        q, sd = np.zeros(size), np.zeros((len(jobs), 12))
        for m in range(12):
            few = known.take(month <= m + lag)
            f, c = invert(few)
            at = np.arange(len(jobs)) * 12 + m
            q[at], sd[:, m] = f[at], np.sqrt(np.diag(c))[at]
        first = np.sqrt(np.diag(p.b)[:size]).reshape(-1, 12)
        out["lag"].append(
            dict(
                lag=lag,
                kept=(sd / first).mean(),
                by_source=(sd / first).mean(1),
                miss=rms(a @ q - truth),
                months=rms(q - w["q"].ravel()),
            )
        )

    # ties that aren't there
    watch = jobs.index((CONFIG["watch"][0], REGIONS.index(CONFIG["watch"][1])))
    m = CONFIG["month"]
    column = runs["column"][:, m].reshape(size, -1)
    u = watch * 12 + m
    joint = sure.b[u] @ column
    spread = np.sqrt(np.einsum("ub,uv,vb->b", column, sure.b, column))
    ties = {"exact": joint / spread / np.sqrt(sure.b[u, u])}
    rng = np.random.default_rng(CONFIG["seed"])
    for count in CONFIG["members"]:
        v = rng.standard_normal((count, size)) @ root.T
        c, s = v @ column, v[:, u]
        c, s = c - c.mean(0), s - s.mean()
        ties[str(count)] = (s @ c) / np.sqrt((s @ s) * (c**2).sum(0))
    lat, lon = np.meshgrid(ROWS, COLUMNS, indexing="ij")
    there = np.stack([lat.ravel(), lon.ravel()], 1)
    out["ties"] = dict(maps=ties, apart=far(middles()[watch : watch + 1], there)[0])

    # the long runs, which see the satellite alone: so does the closed answer. In the
    # known world they know the offsets, and the first air is that of the maps
    a, few = yearly(p), real(runs, eye="sat")
    q, cov = invert(few)
    known = replace(p, y=w["y"] - p.h[:, size:] @ w["some"])
    own = known_world(runs, few)
    sure = few.b.copy()
    belts = ends(p)[1]
    sure[belts, belts] = 1e-12 * np.eye(belts.stop - belts.start)
    kq, kcov = invert(replace(few, y=own["y"] - few.h[:, size:] @ own["some"], b=sure))
    out["real"] = table(few, q, cov)
    out["known"] = dict(**table(few, kq, kcov), truth=prior().sum(1) + truth)
    out["runs"] = {}
    usual = prior()
    for name in RUN["runs"]:
        f = np.load(HERE / f"fits/filter_{name}.npz")
        runs_out = {}
        months = lambda v: v.reshape(*v.shape[:-3], 12, 2, *v.shape[-2:]).mean(-3)
        pick = lambda v: np.stack(
            [
                v[..., ("rest", "wetlands").index(k), regions().ravel() == i].sum(-1)
                for k, i in jobs
            ],
            -2,
        )  # (..., source, month)
        members = pick(months(f["members"].astype(float)))
        for n, story in enumerate(("real", "known")):
            mean = pick(months(f["means"][n].astype(float)))
            full = np.concatenate([mean.ravel(), (q if story == "real" else kq)[size:]])
            t = p if story == "real" else known
            runs_out[story] = dict(
                found=usual.sum(1) + mean.sum(-1),
                months=mean.sum(0) + usual.sum(0),
                wet=sum(
                    mean[i] + usual[i]
                    for i, (k, _) in enumerate(jobs)
                    if k == "wetlands"
                ),
                misses=score(t, full),
                map=f["means"][n].astype(float).sum(1).sum(0).reshape(46, 72) / 2,
                misfit=f["misfit"][:, n],
            )
        runs_out["sd"] = members.sum(-1).std(0, ddof=1)
        runs_out["sum_sd"] = float(members.sum((1, 2)).std(ddof=1))
        out["runs"][name] = runs_out
    out["misses"] = dict(
        known=dict(
            maps=rms(truth),
            exact=rms(a @ kq - truth),
            **{
                k: rms(v["known"]["found"] - prior().sum(1) - truth)
                for k, v in out["runs"].items()
            },
        ),
        real=dict(maps=score(p, 0 * q), exact=score(p, q)),
    )
    save("local_filter", out)
    return out


if __name__ == "__main__":
    print(f"wrote {HERE / 'fits/local_filter.json'}: {len(main())} parts")
