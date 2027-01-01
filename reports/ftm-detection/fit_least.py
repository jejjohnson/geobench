"""The numbers of tutorial 25.4: seen by at least one. Two sensors on one plane, teams
over one picture, satellites on other days, and a curve that we don't know for sure."""

import json

import numpy as np
import pandas as pd
from curves import CONFIG as CURVE, HERE, Curve, band, in_usual_wind
from fit_curves import releases
from fit_metered import CONFIG as METERED
from scipy.special import expit, logsumexp, ndtr

from geobench.tutorials.settings import read_settings


CONFIG = read_settings(__file__)
REPORTS = HERE.parent


def eyes(rng):
    """Insight M's two spectrometers on one plane. Each has a probit curve, and ρ says
    how alike their luck is: with independent luck it is 0."""
    table = releases("insight")[0]
    table = table[table.wind.notna()]
    x = in_usual_wind(table.rate, table.wind)
    top = 1 - CONFIG["slip"]
    a, b = table.one.to_numpy(bool), table.two.to_numpy(bool)
    fits = [Curve(x, s, shape="probit", ceiling=top) for s in (a, b)]
    peaks = [f.peak() for f in fits]
    u = np.array([f.inner(q)[0] for f, q in zip(fits, peaks, strict=True)])
    rule = CONFIG["correlation"]
    rhos = np.linspace(rule["from"], rule["to"], rule["count"])
    nodes, weights = np.polynomial.hermite_e.hermegauss(rule["nodes"])
    weights = weights / weights.sum()
    # the chance of each pair of answers, given the luck z that the two share
    answers = np.array([a, b])[..., None]
    logs = []
    for rho in rhos:
        # shared luck of variance |ρ|; a negative ρ flips it for the second eye
        root, own = np.sqrt(abs(rho)), np.sqrt(1 - abs(rho))
        flip = np.array([1.0, np.sign(rho) or 1.0])[:, None, None]
        inner = (u[..., None] + flip * root * nodes) / own
        p = top * ndtr(inner)
        each = np.log(np.where(answers, p, 1 - p)).sum(0)
        logs.append(logsumexp(each + np.log(weights), axis=1).sum())
    logs = np.array(logs)
    share = np.exp(logs - logs.max())
    share /= share.sum()
    low, half, high = np.interp(CURVE["band"], np.cumsum(share), rhos)
    p = top * ndtr(u)
    least, most = CONFIG["near"]
    near = (table.rate > least) & (table.rate <= most)
    near = near.to_numpy()
    # somebody who knows less: only the rate, or nothing but the share
    blind = [Curve(np.log(table.rate), s, shape="probit", ceiling=top) for s in (a, b)]
    rate_only = np.array([c.chance(c.peak(), c.x)[0] for c in blind])
    flat = np.array([s[near].mean() for s in (a, b)])[:, None]
    differ = lambda p: float((p[0] * (1 - p[1]) + p[1] * (1 - p[0])).sum())
    counts = lambda keep: dict(
        passes=int(keep.sum()),
        both=int((a & b & keep).sum()),
        one=int((a & ~b & keep).sum()),
        two=int((~a & b & keep).sum()),
        neither=int((~a & ~b & keep).sum()),
        if_apart=dict(
            both=float((p[0] * p[1])[keep].sum()),
            one_of_them=float((p[0] * (1 - p[1]) + p[1] * (1 - p[0]))[keep].sum()),
            neither=float(((1 - p[0]) * (1 - p[1]))[keep].sum()),
        ),
    )
    return dict(
        all=counts(np.ones(len(a), bool)),
        near=counts(near),
        differ=dict(
            seen=int((a != b)[near].sum()),
            flat=differ(np.repeat(flat, near.sum(), 1)),
            rate=differ(rate_only[:, near]),
            wind=differ(p[:, near]),
        ),
        halves=[float(np.exp(q[0])) for q in peaks],
        rho=dict(low=float(low), half=float(half), high=float(high)),
        rhos=rhos.tolist(),
        density=(share / share.max()).tolist(),
        against_zero=float(logs.max() - np.interp(0.0, rhos, logs)),
        rate=table.rate.round(2).tolist(),
        wind=table.wind.round(2).tolist(),
        one=a.astype(int).tolist(),
        two=b.astype(int).tolist(),
    )


def teams():
    """The teams that read the same picture of Sentinel-2: how often at least one saw
    it, and how often that would be if their luck were apart."""
    metered = json.loads((HERE / "fits/metered.json").read_text())
    rows = [
        p for p in metered["passes"] if p["clear"] and p["rate"] > METERED["nothing"]
    ]
    some = sum(p["teams_saw"] for p in rows) / sum(p["teams"] for p in rows)
    return dict(
        pictures=[
            dict(
                day=p["day"],
                rate=p["rate"],
                wind=p["wind"],
                of=p["teams"],
                saw=p["teams_saw"],
            )
            for p in rows
        ],
        share=some,
        at_least_one=sum(p["teams_saw"] > 0 for p in rows),
    )


def clouds():
    """Sentinel-2 and Landsat over the Permian in 2024: how cloudy each pass was."""
    file = REPORTS / "xev-permian-looks/data/overpasses.json"
    both = json.loads(file.read_text())
    share = {
        name: {when[:10]: cloud / 100 for when, cloud in rows}
        for name, rows in both.items()
    }
    days = sorted(set.intersection(*map(set, share.values())))
    a, b = (np.array([share[n][d] for d in days]) for n in share)
    mean = {n: float(np.mean(list(s.values()))) for n, s in share.items()}
    return dict(
        cloudy=mean,
        passes={n: len(s) for n, s in share.items()},
        days=[
            dict(day=d, one=float(x), two=float(y))
            for d, x, y in zip(days, a, b, strict=True)
        ],
        # a sky that covers 70 % for one covers the same 70 % for the other
        both_dark=float(np.minimum(a, b).mean()),
        if_apart=float(a.mean() * b.mean()),
        # clouds of the same day that lie anyhow
        if_anyhow=float((a * b).mean()),
    )


def station(cloudy):
    """The compressor station, seen by Sentinel-2 again and again: what we don't know of
    the curve, of the wind and of the clouds doesn't go away with more looks."""
    metered = json.loads((HERE / "fits/metered.json").read_text())
    half, steep = np.array(metered["shift"]["draws"]).T
    rate = CONFIG["station"]["rate"]
    chance = lambda wind: expit(steep * (in_usual_wind(rate, wind) - np.log(half)))
    p = chance(CONFIG["station"]["wind"])
    looks = np.arange(CONFIG["many"] + 1)
    clear = 1 - cloudy
    sure = 1 - (1 - clear * p.mean()) ** looks
    unsure = 1 - ((1 - clear * p[:, None]) ** looks).mean(0)
    winds = pd.read_csv(HERE / "data/winds.csv").wind.to_numpy()
    by_wind = np.stack([chance(w) for w in winds])  # (winds, draws)
    # the wind is drawn afresh for each look, or one wind for all looks of a day
    mean = by_wind.mean(0)
    return dict(
        chance=dict(mean=float(p.mean()), **band(p)),
        clear=clear,
        looks=looks.tolist(),
        sure=sure.tolist(),
        unsure=unsure.tolist(),
        winds=winds.tolist(),
        over_winds=float(mean.mean()),
        two_same_wind=float((1 - (1 - by_wind) ** 2).mean()),
        two_other_wind=float((1 - (1 - by_wind.mean(0)) ** 2).mean()),
    )


def fleet():
    """The curve of each instrument, by its half-point at 3 m/s and its slope."""
    conditions = json.loads((HERE / "fits/conditions.json").read_text())
    metered = json.loads((HERE / "fits/metered.json").read_text())
    wind = lambda name: conditions["real"][name]["ways"]["over"]
    desert = [s for s in conditions["grounds"]["scenes"] if s["kind"] == "desert"]
    pick = lambda w: dict(half=w["half"]["best"], slope=w["slope"]["best"])
    return dict(
        insight=pick(wind("insight")),
        tanager=dict(
            half=float(np.exp(np.mean([np.log(s["half"]["best"]) for s in desert]))),
            slope=float(np.mean([s["slope"]["best"] for s in desert])),
        ),
        sentinel=dict(
            half=float(metered["shift"]["half"]["half"]),
            slope=float(metered["curves"]["both"]["slope"]["half"]),
        ),
    )


if __name__ == "__main__":
    rng = np.random.default_rng(CONFIG["seed"])
    sky = clouds()
    out = dict(
        eyes=eyes(rng),
        teams=teams(),
        clouds=sky,
        station=station(sky["cloudy"]["sentinel2"]),
        fleet=fleet(),
    )
    (HERE / "fits/least.json").write_text(json.dumps(out, allow_nan=False))
    e = out["eyes"]
    print(e["all"], e["near"], e["differ"], e["halves"], e["rho"], e["against_zero"])
    print({k: v for k, v in out["teams"].items()})
    print({k: v for k, v in sky.items()})
    print({k: v for k, v in out["station"].items() if k not in ("draws",)})
    print(out["fleet"])
