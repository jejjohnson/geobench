"""Every buoy plays the new one, in ten weeks of the winter: forecasts from its own readings, from one setting for all
buoys, and from a group.

Writes `fits/judge.json`. Exact on a grid; only the draws of the averages are random, with fixed seeds.
"""

import json
from concurrent.futures import ProcessPoolExecutor

import numpy as np
from model import (
    AXES,
    DAY,
    HERE,
    alone,
    belief,
    buoys,
    group,
    predict,
    quantiles,
    record,
    scores,
    share,
)


DAYS = 1, 2, 4, 7, 14  # that the new buoy has
PAST = 14 * DAY  # readings of each neighbour
AHEAD = 2 * DAY
WEEKS = range(PAST, 80 * DAY, 7 * DAY)  # when the new buoy has its readings
DRAWS = 60


def look(job):
    return scores(*record(*job))


def forecast(t, y, new, log, seed):
    """The average over the settings, as one Gaussian."""
    p, rng = share(log), np.random.default_rng(seed)
    picks = [
        np.unravel_index(i, p.shape) for i in rng.choice(p.size, DRAWS, p=p.ravel())
    ]
    m, v = np.stack(
        [
            np.stack(
                predict(
                    t,
                    y,
                    new,
                    *(at[i] for at, i in zip(AXES.values(), pick, strict=True)),
                )
            )
            for pick in picks
        ],
        1,
    )
    return m.mean(0), v.mean(0) + m.var(0)


def case(job):
    """One new buoy at one time."""
    z, own, past, end, seed = job
    centre, spread = group(past)
    t1, truth = record(z, end, end + AHEAD)
    rows = {}
    for days, log in own.items():
        t, y = record(z, end - days * DAY, end)
        if len(y) < 4 or len(truth) < 8:
            continue
        ways = dict(
            alone=log + alone(),
            same=log + sum(past) + alone(),
            group=log + belief(centre, spread),
        )
        rows[days] = {}
        for name, score in ways.items():
            m, v = forecast(t, y, t1, score, seed)
            rows[days][name] = dict(
                nats=(-0.5 * ((truth - m) ** 2 / v + np.log(2 * np.pi * v))).tolist(),
                off=(truth - m).tolist(),
                sd=np.sqrt(v).tolist(),
                settings=quantiles(share(score)),
            )
        rows[days]["last"] = dict(off=(truth - y[-1]).tolist())
    return dict(centre=np.exp(centre).tolist(), spread=spread.tolist(), days=rows)


if __name__ == "__main__":
    names, lat, lon, z = buoys()
    ends = [w for w in WEEKS if w + AHEAD <= z.shape[1]]
    with ProcessPoolExecutor(4) as pool:
        season = list(pool.map(look, [(row, 0, z.shape[1]) for row in z]))
        jobs = [(z[b], e - PAST, e) for e in ends for b in range(len(z))]
        past = dict(
            zip(
                [(e, b) for e in ends for b in range(len(z))],
                pool.map(look, jobs),
                strict=True,
            )
        )
        jobs = [
            (z[b], e - d * DAY, e) for e in ends for b in range(len(z)) for d in DAYS
        ]
        own = dict(
            zip(
                [(e, b, d) for e in ends for b in range(len(z)) for d in DAYS],
                pool.map(look, jobs),
                strict=True,
            )
        )
        jobs = [
            (
                z[b],
                {d: own[e, b, d] for d in DAYS},
                [past[e, a] for a in range(len(z)) if a != b],
                e,
                100 * i + b,
            )
            for i, e in enumerate(ends)
            for b in range(len(z))
        ]
        cases = list(pool.map(case, jobs))
    truth = [quantiles(share(s + alone())) for s in season]
    said = dict(
        names=names.tolist(),
        lat=lat.tolist(),
        lon=lon.tolist(),
        season=truth,
        ends=ends,
        table={},
        cases=[],
    )
    for n, q in zip(names, truth, strict=True):
        print(n, {k: np.round(v, 3).tolist() for k, v in q.items()})
    index = [(e, b) for e in ends for b in range(len(z))]
    for d in DAYS:
        said["table"][d] = {}
        for way in ("alone", "same", "group"):
            rows = [
                (b, c["days"][d][way])
                for (_, b), c in zip(index, cases, strict=True)
                if d in c["days"]
            ]
            off, sd, nats = (
                np.concatenate([r[k] for _, r in rows]) for k in ("off", "sd", "nats")
            )
            said["table"][d][way] = dict(
                cases=len(rows),
                nats=float(nats.mean()),
                error=float(np.sqrt((off**2).mean())),
                sd=float(np.sqrt((sd**2).mean())),
                inside=float((abs(off) < 1.96 * sd).mean()),
                miss={
                    k: float(
                        np.sqrt(
                            np.mean(
                                [
                                    np.log(r["settings"][k][1] / truth[b][k][1]) ** 2
                                    for b, r in rows
                                ]
                            )
                        )
                    )
                    for k in AXES
                },
                hold={
                    k: float(
                        np.mean(
                            [
                                r["settings"][k][0]
                                <= truth[b][k][1]
                                <= r["settings"][k][2]
                                for b, r in rows
                            ]
                        )
                    )
                    for k in AXES
                },
            )
            print(
                d,
                way,
                {
                    k: round(v, 3) if isinstance(v, float) else v
                    for k, v in said["table"][d][way].items()
                    if not isinstance(v, dict)
                },
                {k: round(v, 2) for k, v in said["table"][d][way]["miss"].items()},
                {k: round(v, 2) for k, v in said["table"][d][way]["hold"].items()},
            )
        off = np.concatenate(
            [c["days"][d]["last"]["off"] for c in cases if d in c["days"]]
        )
        said["table"][d]["last"] = dict(error=float(np.sqrt((off**2).mean())))
        print(d, "last", said["table"][d]["last"])
    for (e, b), c in zip(index, cases, strict=True):
        said["cases"].append(
            dict(
                end=e,
                buoy=b,
                centre=c["centre"],
                spread=c["spread"],
                nats={
                    d: {
                        w: float(np.mean(r[w]["nats"]))
                        for w in ("alone", "same", "group")
                    }
                    for d, r in c["days"].items()
                },
            )
        )
    print(
        "group spread",
        np.median([c["spread"] for c in cases], 0),
        "centre",
        np.median([c["centre"] for c in cases], 0),
    )
    (HERE / "fits").mkdir(exist_ok=True)
    (HERE / "fits/judge.json").write_text(json.dumps(said, indent=1))
