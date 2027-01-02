"""The numbers of tutorial 33.2, from the long runs. Writes `fits/backwards.json`."""

from dataclasses import replace

import numpy as np
from fit_regions import score, table
from inverse import ends, invert, prior, responses, unknowns, yearly
from run_footprints import CONFIG as FEET
from trust import real
from truth import added, known_world
from world import HERE, REGIONS, pattern, regions, save, sources

from geobench.tutorials.runs import rms
from geobench.tutorials.settings import read_settings


CONFIG = read_settings(__file__)
CASES = ("all", "known", "satellite")


def by_source(flux):
    """(kind, month, lat, lon) to the year of each of `unknowns()`."""
    kinds = ("rest", "wetlands")
    return np.array(
        [flux[kinds.index(k)][:, regions() == i].sum() for k, i in unknowns()]
    )


def twice(runs, names, slopes):
    """One reading and one source: once forwards, once with the run backwards."""
    e, out = np.load(HERE / "fits/eyes.npz"), []
    jobs = unknowns()
    for n, name in enumerate(names):
        if name not in FEET["flasks"]:
            continue
        here = (e["flask_site"] == name) & (e["flask_month"] == FEET["flasks"][name])
        there = runs["flasks"][:, here][:, 0]
        for u, (kind, i) in enumerate(jobs):
            for m in range(12):
                back = float((slopes[n, m] * pattern(kind, i, m)).sum())
                out.append(
                    [name, f"{kind}:{REGIONS[i]}", m, float(there[u * 12 + m]), back]
                )
    return out


def main():
    runs, jobs = responses(), unknowns()
    p = real(runs)
    out = dict(sources=[[k, REGIONS[i]] for k, i in jobs], map=regions())
    feet = np.load(HERE / "fits/footprints.npz")
    names, slopes = list(feet["names"].astype(str)), feet["slopes"]
    out["feet"] = dict(names=names, maps=slopes, by_month=slopes.sum((2, 3)))
    pairs = twice(runs, names, slopes)
    there, back = (np.array([v[k] for v in pairs]) for k in (3, 4))
    best = sorted(pairs, key=lambda v: -abs(v[3]))
    out["twice"] = dict(
        pairs=best[:12],
        count=len(pairs),
        worst=float(np.abs(there - back).max()),
        largest=float(np.abs(there).max()),
        points=np.stack([there, back], 1)[np.argsort(-np.abs(there))[:200]],
    )

    # a Tg of January in the months after
    out["memory"] = []
    month = runs["keys"] // 3312
    for kind, name in CONFIG["follow"]:
        n = jobs.index((kind, REGIONS.index(name))) * 12
        column = runs["column"][n]
        near = regions() == REGIONS.index(name)
        out["memory"].append(
            dict(
                source=[kind, name],
                near=column[:, near].mean(1),
                most=column.max((1, 2)),
                apart=column.std((1, 2)),
                mean=column.mean((1, 2)),
                left=runs["burden"][n],
                seen=[
                    float(np.sqrt(np.sum(runs["low"][n][month == m] ** 2)))
                    for m in range(12)
                ],
            )
        )

    window = np.load(HERE / f"fits/window_{'_'.join(CASES)}.npz")
    flux, path, costs = (window[k].astype(float) for k in ("flux", "path", "costs"))
    q, cov = invert(p)
    known = replace(p, y=known_world(runs, p)["y"])
    kq, kcov = invert(known)
    alone = real(runs, eye="sat")
    sq, scov = invert(alone)
    before, a = prior().sum(1), yearly(p)
    more = {k: v.sum(0) for k, v in added().items()}
    usual = sources()["rest"].sum(0) + sources()["wetlands"].sum(0)
    out["prior"], out["usual"] = before, usual
    out["boxes"] = int(flux[0].size)
    out["rounds"] = {}
    out["cases"] = {}
    for n, (case, answer, c, t) in enumerate(
        zip(
            CASES,
            (q, kq, sq),
            (cov, kcov, scov),
            (p, known, alone),
            strict=True,
        )
    ):
        out["rounds"][case] = dict(
            data=costs[:, 0, n],
            prior=costs[:, 1, n],
            whole=[before.sum() + by_source(v[:, None]).sum() for v in path[:, n]],
        )
        mine = by_source(flux[n])
        row = table(t, answer, c)
        left = (
            known.y - window["seen"][n] if case == "known" else p.y - window["seen"][n]
        )
        out["cases"][case] = dict(
            boxes=before + mine,
            regions=row["found"],
            sd=row["sd"],
            prior_sd=row["prior_sd"],
            whole=[float((before + mine).sum()), float(row["found"].sum())],
            change=flux[n].sum((0, 1)),
            sat=rms(left[p.sat]),
            flasks=rms(left[~p.sat]),
            regions_miss=score(t, answer) if case != "satellite" else None,
            some=window["some"][n],
            some_regions=answer[len(jobs) * 12 :],
        )
    # by source, how far the last two rounds still moved the answer
    late = [by_source(path[k, 0][:, None]) for k in (-3, -1)]
    out["moved"] = np.abs(late[1] - late[0])
    # the change after a few rounds, in Tg a year
    out["path"] = path[:, 0].sum(1)
    true = sum(more.values())
    got = flux[1].sum((0, 1))
    w = known_world(runs, p)["q"].sum(1)
    out["known"] = dict(
        true=true,
        by_source=before + w,
        alike=float(np.corrcoef(true.ravel(), got.ravel())[0, 1]),
        misses=dict(
            maps=rms(w), boxes=rms(by_source(flux[1]) - w), regions=rms(a @ kq - w)
        ),
        miss_path=[
            rms(np.array([gap[regions() == i].sum() for i in range(len(REGIONS))]))
            for gap in path[:, 1].sum(1) - true
        ],
    )
    out["offsets"] = q[ends(p)[1]]
    save("backwards", out)
    return out


if __name__ == "__main__":
    print(f"wrote {HERE / 'fits/backwards.json'}: {len(main())} parts")
