"""The numbers of tutorial 33.5: errors of the satellite that look like gas. Writes
`fits/bright_deserts.json`."""

from dataclasses import replace

import numpy as np
from beliefs import tents
from eyes import means
from fit_regions import whole
from inverse import ends, invert, prior, problem, responses, seen, unknowns, yearly
from trust import real
from world import HERE, REGIONS, ROWS, regions, save

from geobench.tutorials.runs import rms
from geobench.tutorials.settings import read_settings


CONFIG = read_settings(__file__)


def bright(p, runs):
    """How much light the ground throws back, for each of the satellite's readings."""
    e = np.load(HERE / "fits/eyes.npz")
    _, _, shine = means(e["sat_day"], e["sat_box"], e["sat_albedo"])
    return shine[seen(runs, p)[: len(shine)]]


def learning(p, shine):
    """The problem with an error that bends with the brightness of the ground."""
    knots = CONFIG["knots"]
    add = np.zeros((len(p.y), len(knots)))
    add[p.sat] = tents(shine, knots)
    size = p.h.shape[1]
    b = np.eye(size + len(knots)) * CONFIG["learn"] ** 2
    b[:size, :size] = p.b
    return replace(p, h=np.hstack([p.h, add]), b=b)


def yearmean(p, v):
    """A map: the mean over the months of a number for each look of the satellite."""
    box = p.site[p.sat].astype(int)
    count = np.bincount(box, minlength=3312)
    with np.errstate(invalid="ignore"):
        return (np.bincount(box, v, 3312) / count).reshape(46, 72)


def calm(v):
    """A running median, which skips what is missing."""
    half = CONFIG["smooth"] // 2
    return np.array(
        [np.nanmedian(v[max(0, i - half) : i + half + 1]) for i in range(len(v))]
    )


def wider(v):
    """The typical height of what is left when neighbouring strips are put together."""
    out = []
    for n in CONFIG["wide"]:
        some = v[: len(v) // n * n].reshape(-1, n).mean(1)
        if np.isfinite(some).sum() > 1:
            out.append(rms(some[np.isfinite(some)]))
    return out


def stripes():
    """Strips along the flight: what's left of each after the smooth part is gone."""
    file, out = np.load(HERE / "data/pixels.npz"), []
    rng = np.random.default_rng(CONFIG["seed"])
    for day in file.files:
        lat, lon, *both = file[day].astype(float)
        x = (lon - lon.mean()) * 111.2 * np.cos(np.deg2rad(lat))
        y = (lat - lat.mean()) * 111.2
        found = {}
        for name, v in zip(("operational", "blended"), both, strict=True):
            best = (0.0, None)
            for turn in np.arange(*CONFIG["turns"]):
                if name == "blended" and turn != found["operational"]["turn"]:
                    continue
                across = x * np.cos(np.deg2rad(turn)) + y * np.sin(np.deg2rad(turn))
                strip = np.floor(across / CONFIG["stripe"]).astype(int)
                strip -= strip.min()
                count = np.bincount(strip)
                mean = np.bincount(strip, v) / np.maximum(count, 1)
                mean[count < CONFIG["fewest"]] = np.nan
                left = mean - calm(mean)
                if np.nanstd(left) > best[0]:
                    best = (
                        np.nanstd(left),
                        dict(turn=float(turn), strips=left, strip=strip),
                    )
            found[name] = best[1]
        wide = {name: wider(f["strips"]) for name, f in found.items()}
        # what strips that don't know of each other would do, on the same way
        holes = np.where(np.isfinite(found["operational"]["strips"]), 0, np.nan)
        noise = [
            (v := rng.standard_normal(len(holes)) + holes) - calm(v)
            for _ in range(CONFIG["repeats"])
        ]
        luck = np.sqrt(np.mean([np.square(wider(v)) for v in noise], 0))
        wide |= {f"{k}_chance": wide[k][0] * luck / luck[0] for k in found}
        keep = np.argsort(rng.random(len(lat)))[: CONFIG["drawn"]]
        out.append(
            dict(
                day=day,
                turn=found["operational"]["turn"],
                strips={k: np.nan_to_num(v["strips"]) for k, v in found.items()},
                wide=wide,
                lat=lat[keep],
                lon=lon[keep],
                operational=both[0][keep],
                blended=both[1][keep],
            )
        )
    return out


def main():
    runs, jobs = responses(), unknowns()
    p = real(runs)
    shine = bright(p, runs)
    size = len(jobs) * 12
    old = problem(runs, product="operational")
    old = old.take(
        np.concatenate(
            [
                np.full(p.sat.sum(), True),
                np.isin(old.site[old.sat.sum() :], p.site[~p.sat]),
            ]
        )
    )
    wrong = (old.y - p.y)[p.sat]  # operational less corrected
    out = dict(
        sources=[[k, REGIONS[i]] for k, i in jobs], map=regions(), prior=prior().sum(1)
    )
    edges = np.arange(0, 0.65, 0.05)
    bins = np.digitize(shine, edges) - 1
    out["bias"] = dict(
        map=yearmean(p, wrong),
        shine=yearmean(p, shine),
        mean=wrong.mean(),
        sd=wrong.std(),
        curve=[
            [
                edges[k] + 0.025,
                int((bins == k).sum()),
                wrong[bins == k].mean(),
                wrong[bins == k].std(),
            ]
            for k in range(len(edges))
            if (bins == k).sum() > 30
        ],
        by_region=[
            [r, float(wrong[here].mean()), float(shine[here].mean()), int(here.sum())]
            for i, r in enumerate(REGIONS)
            if (here := (regions().ravel()[p.site[p.sat].astype(int)] == i)).any()
        ],
    )

    a = yearly(p)
    q, cov = invert(p)
    gain = (cov @ (p.h.T / p.r))[:, p.sat]  # Tg for a ppb in one reading
    push = a @ gain  # (source of the year, reading)
    box = p.site[p.sat].astype(int)
    # who votes: what a ppb in one box, the whole year, does to each source
    out["votes"] = np.stack([np.bincount(box, v, 3312).reshape(46, 72) for v in push])
    # 10 ppb over the bright ground, with and without offsets that could take it
    plain = real(runs, offsets=False)
    _, pcov = invert(plain)
    plain_push = yearly(plain) @ (pcov @ (plain.h.T / plain.r))[:, plain.sat]
    here = shine > CONFIG["bright"]
    out["desert"] = dict(
        readings=int(here.sum()),
        with_offsets=CONFIG["push"] * push[:, here].sum(1),
        without=CONFIG["push"] * plain_push[:, here].sum(1),
        sd=np.sqrt(np.diag(a @ cov @ a.T)),
        map=yearmean(p, here * 1.0),
        everywhere=dict(
            with_offsets=CONFIG["push"] * push.sum(1),
            without=CONFIG["push"] * plain_push.sum(1),
        ),
    )
    # one region at a time
    where = regions().ravel()[box]
    out["cross"] = np.stack(
        [CONFIG["push"] * push[:, where == i].sum(1) for i in range(len(REGIONS))]
    )

    # the operational product in place of the corrected one
    def answer(t):
        t_q, t_cov = invert(t)
        s = yearly(t)
        return dict(
            found=prior().sum(1) + s @ t_q,
            sd=np.sqrt(np.diag(s @ t_cov @ s.T)),
            whole=whole(t, t_q, t_cov),
            flasks=rms((t.y - t.h @ t_q)[~t.sat]),
            sat=rms((t.y - t.h @ t_q)[t.sat]),
        ), t_q

    swapped = replace(p, y=np.where(p.sat, old.y, p.y))
    out["answers"] = {}
    out["answers"]["corrected"], _ = answer(p)
    out["answers"]["operational"], _ = answer(swapped)
    out["answers"]["operational_plain"], _ = answer(replace(plain, y=swapped.y))
    out["answers"]["corrected_plain"], _ = answer(plain)
    learnt, t_q = answer(learning(swapped, shine))
    knots = len(CONFIG["knots"])
    out["answers"]["learned"] = learnt
    out["learned"] = dict(
        knots=CONFIG["knots"],
        found=t_q[-knots:],
        taken=yearmean(p, tents(shine, CONFIG["knots"]) @ t_q[-knots:]),
    )
    # learning where a real source sits on bright ground: how much of it is taken away?
    known = {}
    for region in ("north_africa", "middle_east"):
        n = jobs.index(("rest", REGIONS.index(region)))
        true = np.zeros(p.h.shape[1])
        true[n * 12 : n * 12 + 12] = 0.5 * prior()[n]  # half as much again
        y = p.h @ true
        got = {}
        for name, t in dict(
            plain=replace(p, y=y), learned=learning(replace(p, y=y), shine)
        ).items():
            t_q, _ = invert(t)
            got[name] = float((yearly(t) @ t_q)[n])
        known[region] = dict(true=float(0.5 * prior()[n].sum()), **got)
    out["taken_away"] = known

    # our own stratosphere
    full = problem(runs, sees="sat")
    full = full.take(
        np.concatenate(
            [
                np.full(p.sat.sum(), True),
                np.isin(full.site[full.sat.sum() :], p.site[~p.sat]),
            ]
        )
    )
    top = (full.y - p.y)[p.sat]  # what the gap gains when our own top is in it
    lat = ROWS[box // 72]
    out["top"] = dict(
        by_lat=[[float(r), float(top[lat == r].mean())] for r in np.unique(lat)],
        map=yearmean(p, top),
    )
    full.r[:] = p.r
    out["answers"]["own_top"], full_q = answer(full)
    bare = replace(full, b=plain.b)
    out["answers"]["own_top_plain"], _ = answer(bare)
    out["offsets"] = dict(
        low=q[ends(p)[1]], full=full_q[ends(p)[1]], sd=np.sqrt(np.diag(cov))[ends(p)[1]]
    )
    out["stripes"] = stripes()
    out["wide"] = [CONFIG["stripe"] * n for n in CONFIG["wide"]]  # km
    out["size"] = size
    save("bright_deserts", out)
    return out


if __name__ == "__main__":
    print(f"wrote {HERE / 'fits/bright_deserts.json'}: {len(main())} parts")
