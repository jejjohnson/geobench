"""Every buoy is lost again and again: where is it after one to seven days, and how warm is the water there?

    pixi run dvc repro reports/gp-lost-raft/dvc.yaml:drift

Five answers for the way (moment matching, the slope, eight places, a thousand particles, or a point that knows the
map's current) and six for the temperature, each against what the buoy measured.
"""

import json
import time

import numpy as np
from model import HERE, Field, Maps, Raft, km, sigma_points, spread, tracks
from scipy.special import erf, logsumexp

from geobench.tutorials.runs import run_jobs
from geobench.tutorials.settings import read_settings


CONFIG = read_settings(__file__)
AHEAD, STEPS = CONFIG["ahead"], CONFIG["steps"]
WAYS = "exact", "line", "points"


def normal(y, m, v):
    return -0.5 * (y - m) ** 2 / v - 0.5 * np.log(2 * np.pi * v)


def below(limit, m, v):
    return 0.5 * (1 + erf((limit - m) / np.sqrt(2 * v)))


def lost(name, day, keep=False):
    """One buoy, lost on `day`. What each way says for each day after, and the truth."""
    maps, seen, fit = (
        Maps(),
        tracks(),
        json.loads((HERE / "fits/settings.json").read_text()),
    )
    home, before = seen[name, day], seen[name, day - 1]
    rng, raft = (
        np.random.default_rng([CONFIG["seed"], day, *name.encode()]),
        Raft(fit["memory"], fit["missed"], STEPS),
    )
    current = lambda d, c: Field(*maps.cells("current", d, home, c), *fit["current"])
    water = lambda d, c: Field(*maps.cells("water", d, home, c), *fit["water"])
    # the last day says what the map misses now
    way = -km(before, home)
    zero = np.zeros(2)
    w = way - 0.5 * (
        current(day - 1, zero).at(-way[None])[0][0]
        + current(day, zero).at(zero[None])[0][0]
    )
    m0, S0 = (
        np.r_[zero, fit["memory"] * w],
        np.diag(
            [
                *2 * [CONFIG["last"] ** 2],
                *2 * [fit["missed"] ** 2 * (1 - fit["memory"] ** 2)],
            ]
        ),
    )
    state = {k: (m0, S0) for k in WAYS}
    cloud = rng.multivariate_normal(m0, S0, CONFIG["particles"])
    point, noise, rows, kept, seconds = (
        m0.copy(),
        fit["reading"] ** 2,
        [],
        [],
        dict.fromkeys((*WAYS, "particles"), 0.0),
    )
    for k in range(1, AHEAD + 1):
        for h in range(STEPS):
            # noon to midnight has the map of one day, midnight to noon that of the next
            field = current(day + k - 1 + (h >= STEPS / 2), state["exact"][0][:2])
            for one in WAYS:
                begin = time.perf_counter()
                state[one] = getattr(raft, one)(field, *state[one])
                seconds[one] += time.perf_counter() - begin
            begin = time.perf_counter()
            cloud = raft.particles(field, cloud, rng)
            seconds["particles"] += time.perf_counter() - begin
            point = raft._join(point[:2], point[2:], field.at(point[None, :2])[0][0])
        truth = seen.get((name, day + k))
        if truth is None:
            continue
        at, celsius = km(truth, home), truth[2] - fit["offset"]
        places = {one: (m[:2], S[:2, :2]) for one, (m, S) in state.items()} | {
            "particles": spread(cloud[:, :2])
        }
        row = dict(
            name=name,
            start=day,
            k=k,
            away=float(np.hypot(*at)),
            still=float(np.hypot(*at)),
            point=float(np.hypot(*(at - point[:2]))),
        )
        for one, (m, S) in places.items():
            d2 = (at - m) @ np.linalg.solve(S, at - m)
            row |= {
                f"{one}_km": float(np.hypot(*(at - m))),
                f"{one}_place": float(
                    -0.5 * d2 - 0.5 * np.log(np.linalg.det(2 * np.pi * S))
                ),
                f"{one}_in": float(d2 < 4.605),
                f"{one}_sd": float(np.sqrt(np.trace(S) / 2)),
            }
        field = water(day + k, places["exact"][0])
        m, S = places["exact"]
        guess, moved, error, _ = field.under(m, S)
        flat, v0 = field.at(m[None])
        few, v1 = field.at(sigma_points(m, S))
        g = field.slope(m)[0]
        some, v2 = field.at(cloud[:, :2])
        says = dict(
            known=(flat[0, 0], v0[0]),
            line=(flat[0, 0], v0[0] + g @ S @ g),
            points=(few.mean(), few.var() + v1.mean()),
            exact=(guess[0], moved[0, 0] + error),
            true_place=tuple(a.item() for a in field.at(at[None])),
        )  # fmt: skip
        row |= dict(
            place_var=float(moved[0, 0]),
            map_var=float(error),
            celsius=float(celsius),
            last=float(home[2] - fit["offset"]),
        )
        for one, (mean, v) in says.items():
            row |= {
                f"{one}_mean": float(mean),
                f"{one}_var": float(v),
                f"{one}_nats": float(normal(celsius, mean, v + noise)),
                f"{one}_cold": float(below(CONFIG["cold"], mean, v + noise)),
            }
        some, v2 = some[:, 0], v2 + noise
        row |= dict(
            particles_mean=float(some.mean()),
            particles_var=float(some.var() + v2.mean() - noise),
            particles_nats=float(
                logsumexp(normal(celsius, some, v2)) - np.log(len(some))
            ),
            particles_cold=float(below(CONFIG["cold"], some, v2).mean()),
            particles_rank=float(
                (0.5 * (1 + erf((celsius - some) / np.sqrt(2 * v2)))).mean()
            ),
        )
        rows.append(row)
        if keep:
            kept.append(
                dict(
                    truth=at,
                    celsius=celsius,
                    cloud=cloud[:, :2].copy(),
                    warm=some,
                    warm_var=v2,
                    means={o: p[0] for o, p in places.items()},
                    covs={o: p[1] for o, p in places.items()},
                )
            )
    return dict(
        rows=rows, seconds={k: v / AHEAD / STEPS for k, v in seconds.items()}, kept=kept
    )


def cases():
    seen = tracks()
    ok = lambda n, d: (n, d) in seen and np.isfinite(seen[n, d][2])
    return [
        (n, d)
        for n, d in sorted(seen)
        if d >= CONFIG["first"]
        and (d - CONFIG["first"]) % CONFIG["every"] == 0
        and ok(n, d)
        and (n, d - 1) in seen
        and ok(n, d + AHEAD)
    ]


if __name__ == "__main__":
    import sys

    from drift import lost as job

    begin, tasks = time.perf_counter(), cases()
    print(len(tasks), "losses of", len({n for n, _ in tasks}), "buoys", flush=True)
    if len(sys.argv) > 1:
        tasks = tasks[:: int(sys.argv[1])]
    parts = run_jobs(job, tasks, tasks_per_process=60)
    rows = [
        r
        for p in parts
        for r in p["rows"]
        if np.isfinite(r["celsius"]) and np.isfinite(r["exact_nats"])
    ]
    said = dict(
        rows=rows,
        seconds={
            k: float(np.median([p["seconds"][k] for p in parts]))
            for k in parts[0]["seconds"]
        },
        cases=len(tasks),
        took=time.perf_counter() - begin,
    )
    (HERE / "fits/drift.json").write_text(json.dumps(said))
    print(said["seconds"], f"{said['took']:.0f} s")
