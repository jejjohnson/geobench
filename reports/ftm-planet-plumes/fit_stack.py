"""The numbers of tutorial 34.3: how the noise falls with the days at quiet places, what
the average gives back of leaks that we put there, and eight sites with a real one."""

import concurrent.futures as futures

import numpy as np
from orbits import HERE, save
from stack import ACROSS, ALONG, angle, average, leak, places, rate, turned

from geobench.tutorials.settings import read_settings


CONFIG = read_settings(__file__)


def picture(looks, turn=True):
    """The average of the looks in ppb for a wind of their middle speed, turned with the
    wind or with north on top."""
    speed = np.array([np.hypot(*k["wind"]) for k in looks])
    # an angle of zero leaves east along the first side and north along the second
    cells, gas, of = turned(looks, angle(looks) if turn else np.zeros(len(looks)))
    m = average(cells, gas, speed[of]) / np.median(speed)
    count = np.bincount(cells, minlength=m.size).reshape(m.shape)
    m = np.where(count >= CONFIG["seen"] * len(looks), m, np.nan)  # cells of a few days
    side = np.abs(ACROSS) >= CONFIG["edge"]
    return m - np.nanmean(m[:, side], 1, keepdims=True) if turn else m - np.nanmedian(m)


def smudge(looks, rng):
    """The brightest spot of a leak some way from its source if no day is turned, over
    the brightest one if every day is, and our leak in the two pictures."""
    with_it = leak(looks, CONFIG["tons"], rng)
    x, y = np.meshgrid(ALONG, ACROSS, indexing="ij")
    ring = (np.hypot(x, y) >= CONFIG["ring"][0]) & (np.hypot(x, y) <= CONFIG["ring"][1])
    most = [
        np.nanmax((picture(with_it, t) - picture(looks, t))[ring])
        for t in (False, True)
    ]
    return most[0] / most[1]


def shorter(looks, count, rng):
    """`count` of the looks, drawn without putting one back."""
    return [looks[k] for k in rng.permutation(len(looks))[:count]]


def quiet(job):
    """One quiet place: the false leak for each number of days, and what comes back of a
    leak that we put there."""
    looks, seed = job
    c, rng = CONFIG, np.random.default_rng(seed)
    nothing = []
    for count in c["days"]:
        if count > len(looks):
            nothing.append([np.nan, np.nan])
            continue
        raw, own, _ = rate(shorter(looks, count, rng), rng)
        nothing.append([raw, raw - own])
    raw, own, _ = rate(looks, rng)
    with_it = rate(leak(looks, c["tons"], rng), rng)
    sure = rate(leak(looks, c["tons"], rng, off=False), rng)
    back = [(a - raw) / c["tons"] for a in (with_it[0], sure[0])]
    net = [(a[0] - a[1] - raw + own) / c["tons"] for a in (with_it, sure)]
    return nothing, back, net, raw - own, smudge(looks, rng)


def given_back(looks, rng):
    """The share of a leak at this place that the average gives back once the ground's
    pattern is gone. It is small where the wind blows the same way every day."""
    c = CONFIG
    raw, own, _ = rate(looks, rng)
    a, b, _ = rate(leak(looks, c["tons"], rng, off=False), rng)
    return (a - b - raw + own) / c["tons"]


def site(job):
    """One site: the average as it is and without the ground's pattern, for all days and
    for redrawn days."""
    looks, seed = job
    c, rng = CONFIG, np.random.default_rng(seed)
    raw, own, spread = rate(looks, rng)
    again = []
    for _ in range(c["redraws"]):
        some = [looks[k] for k in rng.integers(len(looks), size=len(looks))]
        a, b, _ = rate(some, rng)
        again.append(a - b)
    return dict(
        days=len(looks),
        wind=np.median([np.hypot(*k["wind"]) for k in looks]),
        raw=raw,
        ground=own,
        net=raw - own,
        gain=given_back(looks, rng),
        swaps=spread,
        redrawn=np.std(again),
        turned=picture(looks),
        north=picture(looks, False),
    )


if __name__ == "__main__":
    c = CONFIG
    table = np.genfromtxt(
        HERE / "data/places.csv", delimiter=",", names=True, dtype=None, encoding=None
    )
    looks = places()
    calm = [
        k
        for k in np.flatnonzero(table["kind"] == "quiet")
        if len(looks[k]) >= c["least"]
    ]
    real = np.flatnonzero(table["kind"] == "leak")
    with futures.ProcessPoolExecutor(c["workers"]) as pool:
        empty = list(pool.map(quiet, [(looks[k], c["seed"] + int(k)) for k in calm]))
        sites = list(pool.map(site, [(looks[k], c["seed"] + int(k)) for k in real]))
    nothing = np.array([e[0] for e in empty], float)  # place x days x (raw, net)
    back, net = (np.array([e[k] for e in empty]) for k in (1, 2))
    spread = np.sqrt(np.nanmean(nothing**2, 0))  # as the average shows it
    # where the wind turns enough, a place gives back a good part of its leak
    gain = net[:, 0]
    good = gain >= c["turns"]
    true = np.sqrt(np.nanmean((nothing[good, :, 1] / gain[good, None]) ** 2, 0))
    last = np.array([e[3] for e in empty])
    false = np.abs(last[good] / gain[good])
    rng = np.random.default_rng(c["seed"])
    # one picture with and without the turn: a leak that we know, at a quiet place
    days = np.array([len(looks[k]) for k in calm])
    place = looks[calm[np.argmax(np.where(days >= c["enough"], gain, 0))]]
    shown = leak(place, c["tons"], rng)
    dull = np.array([e[4] for e in empty])
    out = dict(
        quiet=dict(
            places=len(calm),
            days=days,
            counts=np.isfinite(nothing[..., 0]).sum(0),
            raw=spread[:, 0],
            net=true,
            good=int(good.sum()),
            false=false,
            line=np.quantile(false, c["sure"]),
        ),
        back=dict(raw=back.mean(0), net=net.mean(0), spread=net.std(0)),
        smudge=dict(
            middle=np.median(dull[good]), range=np.quantile(dull[good], [0.05, 0.95])
        ),
        shown=dict(turned=picture(shown), north=picture(shown, False), days=len(shown)),
        sites={},
    )
    for k, s in zip(real, sites, strict=True):
        # the days that we happened to get, and what a quiet place would say
        doubt = np.hypot(s["redrawn"], np.sqrt(np.mean(last**2)))
        out["sites"][str(table["name"][k])] = s | dict(
            said=s["net"] / s["gain"], doubt=doubt / s["gain"]
        )
    save("stack", out)
    print(
        len(calm),
        "gain",
        back.mean(0),
        net.mean(0),
        net.std(0),
        "smudge",
        out["smudge"],
        len(shown),
    )
    print(np.c_[c["days"], out["quiet"]["counts"], spread[:, 0], true].round(2))
    print("line", out["quiet"]["line"])
    for k, s in out["sites"].items():
        print(
            k,
            s["days"],
            *(
                round(float(s[n]), 1)
                for n in (
                    "wind",
                    "raw",
                    "ground",
                    "net",
                    "swaps",
                    "redrawn",
                    "gain",
                    "said",
                    "doubt",
                )
            ),
        )
