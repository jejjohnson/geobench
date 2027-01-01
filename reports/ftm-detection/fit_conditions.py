"""The numbers of tutorial 25.2: what moves the curve. The wind on real releases, and
the ground and the Sun on leaks that we put into real scenes."""

import itertools
import json

import numpy as np
import pandas as pd
from curves import CONFIG as CURVE, HERE, Curve, band, in_usual_wind, log_score
from fit_curves import releases

from geobench.tutorials.settings import read_settings


CONFIG = read_settings(__file__)
USUAL = {**CONFIG["usual"], "wind": CURVE["wind"]}


def logs(table, names):
    """The conditions as logs of what they are times the usual."""
    return np.column_stack(
        [np.log(table[k] / USUAL[k]) for k in names] or [np.empty((len(table), 0))]
    )


def over_wind(table):
    """The log of the rate over the wind, in units of the usual wind."""
    return in_usual_wind(table.rate, table.wind)


def fitted(table, names=(), size=None):
    x = np.log(table.rate) if size is None else size(table)
    return Curve(
        x, table.seen, logs(table, names), priors=[CONFIG["power"]] * len(names)
    )


def told(curve, names, rng):
    """The best fit and its bands, by name."""
    q, _ = curve.draws(rng)
    peak = curve.peak()
    out = dict(
        half=dict(best=float(np.exp(peak[0])), **band(np.exp(q[:, 0]))),
        slope=dict(best=float(np.exp(peak[1])), **band(np.exp(q[:, 1]))),
        fit=float(curve.pointwise(peak).sum()),
    )
    for j, k in enumerate(names):
        out[k] = dict(best=float(peak[2 + j]), **band(q[:, 2 + j]))
    return out


def forecast(train, test, names=(), size=None):
    """The chance of each pass of `test`, from a curve fitted to `train`."""
    c = fitted(train, names, size)
    x = np.log(test.rate) if size is None else size(test)
    return c.chance(c.peak(), x, logs(test, names))[0]


def left_out(table, groups, names=(), size=None):
    """The mean log-score of passes that are forecast without their group."""
    p = np.zeros(len(table))
    for g in np.unique(groups):
        here = groups == g
        p[here] = forecast(table[~here], table[here], names, size)
    return float(log_score(p, table.seen).mean())


def classes(table):
    """Hits and misses in each class of wind."""
    edges, out = CONFIG["winds"], []
    for low, high in itertools.pairwise(edges):
        some = table[(table.wind >= low) & (table.wind < high)]
        alone = fitted(some)
        peak = alone.peak()
        out.append(
            dict(
                low=low,
                high=high,
                passes=len(some),
                seen=int(some.seen.sum()),
                wind=float(some.wind.median()),
                half=float(np.exp(peak[0])),
                slope=float(np.exp(peak[1])),
            )
        )
    return out


def real(name, rng):
    """A test with an aircraft: does the wind matter, and how much?"""
    table = releases(name)[0]
    missing = int(table.wind.isna().sum())
    table = table[table.wind.notna()].reset_index(drop=True)
    groups = np.round(table.rate, 1)
    calm, windy = table.wind < CONFIG["calm"], table.wind >= CONFIG["windy"]
    near = table[windy]
    from_calm = forecast(table[calm], near)
    with_wind = forecast(table[calm], near, size=over_wind)
    ways = dict(none=((), None), wind=(("wind",), None), over=((), over_wind))
    out = dict(
        without_wind=missing,
        rate=table.rate.round(3).tolist(),
        wind=table.wind.round(3).tolist(),
        seen=table.seen.astype(int).tolist(),
        ways={
            w: told(fitted(table, *a), a[0], rng)
            | dict(left_out=left_out(table, groups, *a))
            for w, a in ways.items()
        },
        classes=classes(table),
        calm=dict(
            passes=int(calm.sum()),
            half=float(np.exp(fitted(table[calm]).peak()[0])),
            tested=len(near),
            seen=int(near.seen.sum()),
            expects=float(from_calm.sum()),
            expects_over=float(with_wind.sum()),
            score=float(log_score(from_calm, near.seen).mean()),
            score_over=float(log_score(with_wind, near.seen).mean()),
        ),
    )
    return out


def signal(table):
    """The log of a leak's strength in noises: its rate over the wind, the noise of the
    scene and the line that the scene needs."""
    less = (table.wind / USUAL["wind"]) * (table.noise * table.line)
    return np.log(table.rate / (less / (USUAL["noise"] * USUAL["line"])))


WAYS = {
    "none": ((), None),
    "wind": (("wind",), None),
    "light": (("wind", "light"), None),
    "noise": (("wind", "noise"), None),
    "all": (("wind", "light", "noise", "line"), None),
    "signal": ((), signal),
}


def grounds(rng):
    """Leaks of our own over 16 scenes."""
    table = pd.read_csv(HERE / "implants/grounds.csv")
    scenes = table.scene.to_numpy()
    out = dict(leaks=len(table), ways={}, scenes=[])
    for way, a in WAYS.items():
        out["ways"][way] = told(fitted(table, *a), a[0], rng) | dict(
            left_out=left_out(table, scenes, *a)
        )
    for name, some in table.groupby("scene", sort=False):
        one = told(fitted(some, ("wind",)), ("wind",), rng)
        out["scenes"].append(
            dict(
                scene=name,
                kind=some.kind.iloc[0],
                sun=float(some.sun.iloc[0]),
                light=float(some.light.median()),
                noise=float(some.noise.iloc[0]),
                line=float(some.line.iloc[0]),
                **one,
            )
        )
    # does the wind move the curve, or tilt it?
    low, high, many = CONFIG["grid"]
    grid = np.linspace(low, high, many) * np.log(10)
    out["classes"] = classes(table)
    # the plan's example: a curve from calm air, used in wind, over deserts
    desert = table[table.kind == "desert"]
    a, b = CONFIG["ends"]["calm"]
    quiet = desert[(desert.wind >= a) & (desert.wind < b)]
    leak, windy = np.log(CONFIG["leak"]), CONFIG["ends"]["windy"]
    first = fitted(quiet)
    wise = fitted(desert, size=over_wind)
    shift = np.log(USUAL["wind"] / windy)
    out["example"] = dict(
        leaks=len(quiet),
        half=float(np.exp(first.peak()[0])),
        says=float(first.chance(first.peak(), [leak])[0, 0]),
        really=float(wise.chance(wise.peak(), [leak + shift])[0, 0]),
        curves=dict(
            rate=np.exp(grid).tolist(),
            calm=first.chance(first.peak(), grid)[0].tolist(),
            windy=wise.chance(wise.peak(), grid + shift)[0].tolist(),
        ),
    )
    around = CONFIG["around"]
    close = lambda x, to, factor: np.abs(np.log(x / to)) < np.log(factor)
    near = desert[
        close(desert.wind, windy, around["wind"])
        & close(desert.rate, CONFIG["leak"], around["rate"])
    ]
    out["example"] |= dict(
        tested=len(near),
        seen=int(near.seen.sum()),
        says_all=float(first.chance(first.peak(), np.log(near.rate)).sum()),
        really_all=float(wise.chance(wise.peak(), over_wind(near)).sum()),
    )
    return out


def suns(rng):
    """The same ground and the same leaks under a lower Sun."""
    table, out = pd.read_csv(HERE / "implants/suns.csv"), []
    for (scene, sun), some in table.groupby(["scene", "sun"], sort=False):
        c = fitted(some)
        one = told(c, (), rng)
        out.append(
            dict(
                scene=scene,
                sun=float(sun),
                leaks=len(some),
                seen=int(some.seen.sum()),
                noise=float(some.noise.iloc[0]),
                line=float(some.line.iloc[0]),
                path=float(some.path.iloc[0]),
                half=one["half"],
            )
        )
    return out


def silent():
    """GHGSat's flights of 2021, with a wind for the plumes that were seen alone."""
    table = releases("ghgsat")[0]
    has = table.told > 0
    return dict(
        passes=len(table),
        missed=int((table.seen == 0).sum()),
        missed_with=int((has & (table.seen == 0)).sum()),
        seen_with=int((has & (table.seen == 1)).sum()),
    )


def looks():
    """What came of the passes of satellites over a valve that was open."""
    table = pd.read_csv(HERE / "data/satellites.csv", dtype={"test": str})
    table = table[table.rate > CONFIG["nothing"]]
    table["why"] = table.why.fillna("")
    table["day"] = table.time.str[:10]
    out = []
    for (test, craft), some in table.groupby(["test", "satellite"]):
        day = some.groupby("day").why.agg(set)
        used = day.map(lambda w: "" in w)
        cloudy = day.map(lambda w: "cloud" in w) & ~used
        out.append(
            dict(
                test=test,
                satellite=craft,
                passes=len(day),
                used=int(used.sum()),
                cloud=int(cloudy.sum()),
                other=int((~used & ~cloudy).sum()),
            )
        )
    return out


if __name__ == "__main__":
    rng = np.random.default_rng(CONFIG["seed"])
    out = dict(
        real={name: real(name, rng) for name in CONFIG["aircraft"]},
        grounds=grounds(rng),
        suns=suns(rng),
        silent=silent(),
        looks=looks(),
    )
    (HERE / "fits/conditions.json").write_text(json.dumps(out, allow_nan=False))
    short = lambda d: {
        k: [round(float(v[x]), 3) for x in ("best", "low", "high")]
        if isinstance(v, dict)
        else round(v, 4)
        for k, v in d.items()
        if not isinstance(v, str)
    }
    for n, r in out["real"].items():
        print(n, r["without_wind"], r["calm"], *r["classes"], sep="\n  ")
        for w, v in r["ways"].items():
            print("   ", w, short(v))
    g = out["grounds"]
    for w, v in g["ways"].items():
        print("   ", w, short(v))
    for v in [*g["scenes"], *g["classes"]]:
        print(v.get("scene"), short(v))
    print({k: v for k, v in g["example"].items() if k != "curves"}, out["silent"])
    for v in out["suns"]:
        print(v["scene"], short({k: x for k, x in v.items()}))
    print(*out["looks"], sep="\n")
