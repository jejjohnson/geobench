"""The numbers of tutorial 34.5: how large the plumes are that each instrument sees, how
much methane the plumes of TROPOMI carry in a year, and what smaller leaks may add."""

import numpy as np
from cue import table
from orbits import HERE, save
from scipy.ndimage import maximum_filter
from sky import CONFIG as SKY, looks, square_of

from geobench.kb.backends.numpy.extremes import cut_lognormal_cost, maximum_likelihood
from geobench.kb.backends.numpy.statistics import binned_detection_fraction
from geobench.tutorials.settings import read_settings


CONFIG = read_settings(__file__)
TO_TG = 8766e-6  # t/h over a year in Tg


def power(q, low):
    """The exponent of dN/dQ ~ Q^-a above `low`, and the log of the likelihood."""
    a = 1 + len(q) / np.log(q / low).sum()
    return a, len(q) * np.log((a - 1) / low) - a * np.log(q / low).sum()


def bell(q, low):
    """A bell in log Q, cut at `low`: its middle, its width and the log-likelihood."""
    cost = cut_lognormal_cost(q, low)
    best = maximum_likelihood(cost, np.array([np.log(q).mean(), np.log(q).std()]))
    return np.exp(best[0]), best[1], -cost(best)


def sizes(q, rng):
    """What the rates of one instrument say about the sizes of leaks."""
    c = CONFIG
    edges = 10 ** np.arange(*c["steps"])
    number, _ = np.histogram(q, edges)
    mass, _ = np.histogram(q, edges, weights=q)
    width = np.diff(np.log10(edges))
    densest = np.sqrt(edges[1:] * edges[:-1])[np.argmax(number)]
    tails = []
    for times in c["cuts"]:
        low = times * densest
        above = q[q >= low]
        if len(above) < c["enough"]:
            continue
        a, chance = power(above, low)
        again = [
            power(rng.choice(above, len(above)), low)[0] for _ in range(c["draws"])
        ]
        middle, wide, other = bell(above, low)
        tails.append(
            dict(
                low=low,
                count=len(above),
                exponent=a,
                range=np.quantile(again, [0.05, 0.95]),
                bell=[middle, wide],
                bell_ahead=other - chance,
            )
        )
    return dict(
        count=len(q),
        middle=np.median(q),
        edges=edges,
        number=number / len(q) / width,
        mass=mass / mass.sum() / width,
        most=np.sqrt(edges[1:] * edges[:-1])[np.argmax(mass)],
        top=np.sort(q)[::-1][: len(q) // 10].sum() / q.sum(),
        tails=tails,
    )


def below(a, low, cut, high):
    """How much gas the leaks between `low` and `cut` carry for each ton of those between
    `cut` and `high`, if the number of leaks falls as Q^-a all the way."""
    part = lambda x, y: (
        np.log(y / x) if a == 2 else (y ** (2 - a) - x ** (2 - a)) / (2 - a)
    )
    return part(low, cut) / part(cut, high)


def year(plumes, seen, rng):
    """Tg that the plumes of each square carry in a year, if its clear looks stand for all
    hours: the sum of the rates over the number of looks."""
    square = square_of(plumes["lat"], plumes["lon"])
    # a source at the sea is seen by its land: the best of the squares that touch it
    near = maximum_filter(seen, 3, mode=("nearest", "wrap"))
    n = np.maximum(near.ravel()[square], CONFIG["fewest"])
    share = plumes["source_rate_th"] / n * TO_TG
    places, of = np.unique(square, return_inverse=True)
    mass = np.bincount(of, share)
    again = [
        mass[rng.integers(len(mass), size=len(mass))].sum()
        for _ in range(CONFIG["draws"])
    ]
    order = np.sort(mass)[::-1]
    return dict(
        total=mass.sum(),
        range=np.quantile(again, [0.05, 0.95]),
        squares=len(mass),
        most=order[0] / mass.sum(),
        half=int((order.cumsum() < mass.sum() / 2).sum() + 1),
        rarely=float((n <= CONFIG["fewest"]).mean()),
        kinds={
            k: share[plumes["estimated_source_type"] == k].sum()
            for k in np.unique(plumes["estimated_source_type"])
        },
        above={
            str(q): share[plumes["source_rate_th"] >= q].sum() for q in CONFIG["giants"]
        },
    ), share


if __name__ == "__main__":
    c, rng = CONFIG, np.random.default_rng(CONFIG["seed"])
    d, t = np.load(HERE / "data/sharp.npz"), table()
    rate, name = d["rate"].astype(float), d["instrument"]
    sets = {k: rate[np.isin(name, v) & (rate > 0)] for k, v in c["sets"].items()}
    sets["tropomi"] = t["source_rate_th"].astype(float)
    seen = looks()
    total, share = year(t, seen, rng)
    # every plume stands for those of its size that are missed in a clear look
    p = np.load(HERE / "fits/planted.npz")
    p = {
        k: p[k][(p["before"] < 0) & (p["near"] >= SKY["share"])]
        for k in ("rate", "score")
    }
    hit = binned_detection_fraction(
        np.log10(p["rate"]), p["score"] > 0, np.array([-np.inf, *c["bands"], np.inf])
    )
    chance = hit[np.digitize(np.log10(t["source_rate_th"]), c["bands"])]
    land = seen.ravel() > 0
    out = dict(
        sizes={k: sizes(q, rng) for k, q in sets.items()},
        year=total
        | dict(
            caught=hit,
            full={
                str(q): (share / chance)[t["source_rate_th"] >= q].sum()
                for q in c["giants"]
            },
        ),
        looks=dict(
            middle=np.median(seen[seen > 0]),
            few=float((seen.ravel()[land] < 10).mean()),
            plumes=np.median(seen.ravel()[square_of(t["lat"], t["lon"])]),
        ),
    )
    top = out["year"]["full"][str(c["cut"])]
    out["shares"] = dict(
        giants=top,
        small={
            str(a): top * below(a, c["least"], c["cut"], t["source_rate_th"].max())
            for a in c["exponents"]
        },
        least=c["least"],
        cut=c["cut"],
        most=t["source_rate_th"].max(),
    )
    save("total", out)
    print(out["shares"])
    for k, v in out["sizes"].items():
        print(
            k,
            v["count"],
            round(v["middle"], 2),
            "most",
            round(v["most"], 2),
            "top",
            round(v["top"], 2),
            [
                (
                    round(a["low"], 2),
                    a["count"],
                    round(a["exponent"], 2),
                    round(a["bell_ahead"], 1),
                )
                for a in v["tails"]
            ],
        )
    print(out["year"], out["looks"])
