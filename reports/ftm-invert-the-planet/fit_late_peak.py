"""The numbers of tutorial 33.6: when do the wetlands breathe out? Writes
`fits/late_peak.json`."""

from dataclasses import replace

import numpy as np
from inverse import invert, prior, responses, unknowns
from trust import real
from truth import known_world
from world import HERE, REGIONS, TG, field, month_sum, regions, save, sources, weather

from geobench.tutorials.runs import rms
from geobench.tutorials.settings import read_settings


CONFIG = read_settings(__file__)
NORTH = ("boreal_america", "russia", "europe")


def season(v):
    """The month of the peak as a fraction, from the first wave of the year: 0 is the
    middle of January. And how large the wave is next to the mean."""
    v = np.asarray(v, float)
    wave = (v * np.exp(2j * np.pi * np.arange(12) / 12)).sum(-1)
    when = (np.angle(wave) * 12 / (2 * np.pi)) % 12
    return when, 2 * np.abs(wave) / v.sum(-1)


def breathe(area, warm, q10, late=0):
    """Wet area times warmth, in any unit   (12, ...). The soil takes the mean
    of the air over this month and the `late` months before."""
    soil = np.mean([np.roll(warm, k, 0) for k in range(late + 1)], 0)
    # nothing comes out of frozen ground
    return area * q10 ** ((soil - 283.15) / 10) * (soil > 273.15)


def main():
    runs, jobs = responses(), unknowns()
    p = real(runs)
    q, cov = invert(p)
    size = len(jobs) * 12
    wet = [n for n, j in enumerate(jobs) if j[0] == "wetlands"]
    names = [REGIONS[jobs[n][1]] for n in wet]
    warm = weather()[0][:, 0]
    area = np.load(HERE / "data/water.npz")["area"].astype(float)
    inside = [regions() == jobs[n][1] for n in wet]
    maps = dict(wetcharts=sources()["wetlands"], lpj=month_sum(field("wetlands_lpj")))
    before = prior()
    out = dict(names=names, map=regions(), regions=[])
    block = lambda n: slice(n * 12, n * 12 + 12)
    for n, here in zip(wet, inside, strict=True):
        water, heat = area[:, here].sum(1), (warm * area)[:, here].sum(1)
        found = before[n] + q[block(n)]
        out["regions"].append(
            dict(
                water=water / 1e12,
                warm=heat / np.maximum(water, 1) - 273.15,
                wetcharts=maps["wetcharts"][:, here].sum(1),
                lpj=maps["lpj"][:, here].sum(1),
                prior_sd=np.sqrt(np.diag(p.b)[block(n)]),
                found=found,
                sd=np.sqrt(np.diag(cov)[block(n)]),
            )
        )
    groups = dict(
        north=[n for n in wet if REGIONS[jobs[n][1]] in NORTH],
        rest=[n for n in wet if REGIONS[jobs[n][1]] not in NORTH],
        world=wet,
    )
    rng = np.random.default_rng(CONFIG["seed"])
    draws = rng.multivariate_normal(q[:size], cov[:size, :size], CONFIG["draws"])
    first = rng.multivariate_normal(np.zeros(size), p.b[:size, :size], CONFIG["draws"])
    out["groups"] = {}
    theirs = np.load(HERE / "data/others.npz")["ground"] / TG
    soils = month_sum(field("soils"))  # which they count with the wetlands
    for name, which in groups.items():
        a = np.zeros((12, size))
        for n in which:
            a[range(12), n * 12 + np.arange(12)] = 1
        base = before[which].sum(0)
        found = base + a @ q[:size]
        every = base + draws @ a.T
        peak, _ = season(every)
        old, _ = season(base + first @ a.T)
        box = np.any([regions() == jobs[n][1] for n in which], 0)
        out["groups"][name] = dict(
            wetcharts=base,
            lpj=maps["lpj"][:, box].sum(1),
            theirs=(theirs + soils)[:, box].sum(1),
            found=found,
            sd=np.sqrt(np.diag(a @ cov[:size, :size] @ a.T)),
            prior_sd=np.sqrt(np.diag(a @ p.b[:size, :size] @ a.T)),
            peak=dict(
                wetcharts=season(base)[0],
                lpj=season(maps["lpj"][:, box].sum(1))[0],
                theirs=season((theirs + soils)[:, box].sum(1))[0],
                found=season(found)[0],
                range=around(peak),
                prior_range=around(old),
            ),
            top=np.bincount(every.argmax(1), minlength=12) / len(every),
            late=(every[:, 7:10].sum(1) / every[:, 5:10].sum(1)).mean(),
            # heat, water, and the soil that comes behind
            water=area[:, box].sum(1) / 1e12,
            warm=(warm * area)[:, box].sum(1) / area[:, box].sum(1) - 273.15,
            simple={
                f"{k}:{late}": shape(breathe(area, warm, k, late)[:, box].sum(1), base)
                for k in CONFIG["q10"]
                for late in CONFIG["late"]
            },
        )
        # the wet area by warmth, so that the page can turn the knobs itself
        bins = np.arange(CONFIG["warmth"][0], CONFIG["warmth"][1] + 1)
        grounds = [
            np.mean([np.roll(warm, k, 0) for k in range(l + 1)], 0)
            for l in CONFIG["late"]
        ]
        out.setdefault("cells", dict(first=int(bins[0])))[name] = [
            [
                np.histogram(t[m][box] - 273.15, bins, weights=area[m][box])[0] / 1e10
                for m in range(12)
            ]
            for t in grounds
        ]
    # can the eyes tell a north that is a month late?
    move = np.zeros(p.h.shape[1])
    for n in groups["north"]:
        move[block(n)] = np.roll(before[n], CONFIG["shift"]) - before[n]
    signal = p.h @ move
    out["delay"] = dict(
        tg=float(np.abs(move).sum() / 2),
        sat=rms(signal[p.sat]),
        flasks=rms(signal[~p.sat]),
        most=float(np.abs(signal[p.sat]).max()),
        sigma=float(np.sqrt(np.sum(signal**2 / p.r))),
        by_month=[
            float(np.abs(signal[p.sat & (p.month == m)]).max()) for m in range(12)
        ],
        column=np.einsum("u,umrc->mrc", move[:size], runs["column"]),
    )
    got, _ = invert(replace(p, y=signal))
    out["delay"]["back"] = float(got @ move / (move @ move))  # the part that comes back
    # a known world has LPJ's late north
    w = known_world(runs, p)
    kq, _ = invert(replace(p, y=w["y"]))
    out["known"] = {}
    for name, which in groups.items():
        base = before[which].sum(0)
        found = base + sum(kq[block(n)] for n in which)
        true = base + w["q"][which].sum(0)
        out["known"][name] = dict(
            true=true, found=found, peaks=[season(v)[0] for v in (base, true, found)]
        )
    save("late_peak", out)
    return out


def around(months):
    """A 90 % range of a time of the year, as months that may run past December."""
    middle = np.angle(np.exp(2j * np.pi * months / 12).mean()) * 12 / (2 * np.pi)
    off = (months - middle + 6) % 12 - 6
    low, mid, high = np.percentile(off, [5, 50, 95]) + middle % 12
    return [low, mid, high]


def shape(v, like):
    """A season with the same sum as another one."""
    return v / v.sum() * like.sum()


if __name__ == "__main__":
    print(f"wrote {HERE / 'fits/late_peak.json'}: {len(main())} parts")
