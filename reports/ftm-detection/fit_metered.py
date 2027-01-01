"""The numbers of tutorial 25.3: a curve for our own detector, from leaks that we put in
and from releases with a meter on them."""

import json

import numpy as np
import pandas as pd
from curves import CONFIG as CURVE, HERE, SHAPES, Curve, band, in_usual_wind
from fit_conditions import CONFIG as CONDITIONS
from fit_curves import releases
from pictures import CONFIG as RULE, Site, empties, somewhere, strongest

from geobench.tutorials.settings import read_settings


CONFIG = read_settings(__file__)


def quiet(site, rng):
    """What the detector says where there is no gas: at the pad on every empty day, and
    at places near it."""
    days = empties(site)
    maps = {k: site.noises(k) for k in days}
    pad = [strongest(maps[k], site.source) for k in days]
    near = [
        strongest(maps[k], somewhere(site, rng))
        for k in days
        for _ in range(RULE["empties"])
    ]
    return days, pad, near


def winds():
    """The true rate and the wind of each of Sentinel-2's passes, and what the teams
    said. One pass has no anemometer, so it gets the middle of the teams' winds."""
    table = pd.read_csv(HERE / "data/satellites.csv", dtype={"test": str})
    table = table[(table.satellite == "Sentinel-2") & table.rate.notna()]
    table["day"] = table.time.str[:10].str.replace("-", "")
    rows = {}
    for day, some in table.groupby("day"):
        use = some[some.why.isna()]
        said = some.said_wind[some.said_wind > 0].median()
        wind = some.wind.median()
        rows[day] = dict(
            rate=float(some.rate.median()),
            wind=next((float(w) for w in (wind, said) if np.isfinite(w)), None),
            own_wind=bool(np.isfinite(wind)),
            teams=len(use),
            teams_saw=int(use.seen.sum()),
        )
    return rows


def metered(sites, lines):
    """Our detector at the pad, whenever Sentinel-2 came during a test."""
    about, out = winds(), []
    half = CONFIG["show"]["half"]
    for name, site in sites.items():
        for day, row in about.items():
            if day not in site.day:
                continue
            k = site.day.index(day)
            map_ = site.noises(k)
            high = strongest(map_, site.source)
            r, c = site.source
            crop = slice(r - half, r + half), slice(c - half, c + half)
            out.append(
                dict(
                    site=name,
                    day=day,
                    craft=site.about[k]["craft"],
                    clear=bool(site.clear[k]),
                    strongest=high,
                    line=lines[name],
                    seen=int(high > lines[name]),
                    map=map_[crop].round(1).tolist(),
                    light=site.bands[k][(1, *crop)].round(3).tolist(),
                    **row,
                )
            )
    return out


def grid():
    """The logs of the rates that the curves are drawn at."""
    low, high, many = CONFIG["grid"]
    return np.linspace(low, high, many) * np.log(10)


def summary(curve, q):
    """The half-point, the slope and the curve of some draws, with their bands."""
    return dict(
        half=band(np.exp(q[:, 0])),
        slope=band(np.exp(q[:, 1])),
        curve=[band(p) for p in curve.chance(q, grid()).T],
    )


def implanted(table, lines, rng):
    """The curve of our own leaks."""
    seen = (table.strongest > table.site.map(lines)).to_numpy()
    out = {}
    for name in ("both", *lines):
        here = np.ones(len(table), bool) if name == "both" else table.site == name
        some = table[here]
        c = Curve(in_usual_wind(some.rate, some.wind), seen[here])
        q, _ = c.draws(rng)
        free = Curve(
            np.log(some.rate),
            seen[here],
            np.log(some.wind / CURVE["wind"]).to_numpy()[:, None],
            priors=[CONDITIONS["power"]],
        )
        power = free.draws(rng)[0][:, 2]
        out[name] = dict(
            leaks=len(some),
            seen=int(seen[here].sum()),
            peak=c.peak().tolist(),
            power=band(power),
            **summary(c, q),
            draws=q[:: max(len(q) // CONFIG["kept"][0], 1)].round(4).tolist(),
        )
    return out


def shifted(curve, passes, rng):
    """How far the metered passes move the curve of our own leaks: the posterior of a
    shift of the half-point, and with it the curve. The slope stays."""
    q = np.array(curve["draws"])
    x = np.array([in_usual_wind(p["rate"], p["wind"]) for p in passes])
    seen = np.array([p["seen"] for p in passes], bool)
    middle, wide = CONFIG["shift"]
    reach, many, every = (CONFIG["tries"][k] for k in ("reach", "many", "every"))
    tries = np.linspace(middle - reach * wide, middle + reach * wide, many)
    _, yes, no = SHAPES["logistic"]
    u = np.exp(q[:, 1])[:, None, None] * (x - q[:, :1, None] - tries[:, None])
    logs = np.where(seen, yes(u), no(u)).sum(-1)  # (draws, tries)
    logs = logs - 0.5 * ((tries - middle) / wide) ** 2
    weight = np.exp(logs - logs.max())
    share = weight.sum(0) / weight.sum()
    pick = rng.choice(weight.size, CONFIG["kept"][1], p=weight.ravel() / weight.sum())
    which, shift = np.unravel_index(pick, weight.shape)
    half = np.exp(q[which, 0] + tries[shift])
    at = np.cumsum(share) - share / 2
    low, middle_, high = np.interp(CURVE["band"], at, tries)
    return dict(
        factor=dict(
            low=float(np.exp(low)),
            half=float(np.exp(middle_)),
            high=float(np.exp(high)),
        ),
        half=band(half),
        tries=np.exp(tries[::every]).tolist(),
        density=(share[::every] / share.max()).tolist(),
        # draws of the half-point and the slope of real leaks, which belong together
        draws=np.stack([half, np.exp(q[which, 1])], 1).round(4).tolist(),
    )


def free(x, seen, rng):
    """A curve of its own for a few answers: the same prior as everywhere for the slope,
    and a half-point that may be far off."""
    c = Curve(x, seen)
    c.prior[0] = (np.median(c.x), CONFIG["free"])
    return summary(c, c.draws(rng)[0])


def teams(passes, rng):
    """The curve of the people who looked at the same pictures: one answer for each."""
    x, seen = [], []
    for p in passes:
        x += [in_usual_wind(p["rate"], p["wind"])] * p["teams"]
        seen += [1] * p["teams_saw"] + [0] * (p["teams"] - p["teams_saw"])
    return free(x, seen, rng)


def finds_only():
    """What happens to the curve of Insight M if the misses are lost on the way."""
    table = releases("insight")[0]
    rate, seen = np.log(table.rate), table.seen.to_numpy(bool)
    out = []
    for keep in CONFIG["misses"]:
        # a miss that is left out now and then: each counts as a part of a pass
        c = Curve(rate, seen)
        weight = np.where(seen, 1.0, keep)
        c.log_density = lambda q, c=c, w=weight: (
            (c.pointwise(q) * w).sum(1) + c.log_prior(q)
        )
        peak = c.peak()
        out.append(
            dict(
                kept=keep,
                half=float(np.exp(peak[0])),
                slope=float(np.exp(peak[1])),
            )
        )
    return dict(rows=out, passes=len(rate), missed=int((~seen).sum()))


def design(rng):
    """Where should the metered passes go? Many made-up tests for each aim."""
    rule = CONFIG["design"]
    table = releases("insight")[0]
    truth = Curve(np.log(table.rate), table.seen).peak()
    chance = SHAPES["logistic"][0]
    steep = np.exp(truth[1])
    at = np.log(np.array(rule["shares"]) / (1 - np.array(rule["shares"])))
    right = truth[0] + at / steep
    out = []
    aims = [(n, f, 1.0) for n, f in rule["aims"].items()]
    aims.append(("astray", rule["aims"]["close"], rule["astray"]))
    for name, factor, off in aims:
        wrong = []
        for _ in range(rule["times"]):
            x = (
                truth[0]
                + np.log(off)
                + np.log(factor) * rng.uniform(-1, 1, rule["passes"])
            )
            seen = rng.random(len(x)) < chance(steep * (x - truth[0]))
            q = Curve(x, seen).peak()
            wrong.append(q[0] + at / np.exp(q[1]) - right)
        wrong = np.exp(np.sqrt(np.mean(np.square(wrong), 0)))
        out.append(
            dict(
                aim=name,
                factor=factor,
                low=float(np.exp(truth[0]) * off / factor),
                high=float(np.exp(truth[0]) * off * factor),
                wrong=wrong.tolist(),
            )
        )
    return out


if __name__ == "__main__":
    rng = np.random.default_rng(CONFIG["seed"])
    sites = {name: Site(name) for name in RULE["sources"]}
    empty = {name: quiet(site, rng) for name, site in sites.items()}
    lines = {n: float(np.quantile(e[2], 1 - RULE["wrong"])) for n, e in empty.items()}
    table = pd.read_csv(HERE / "implants/hidden.csv")
    # where the ground itself is above the line, a find wouldn't be ours
    hidden = table.without <= table.site.map(lines)
    table = table[hidden]
    curves = implanted(table, lines, rng)
    passes = metered(sites, lines)
    real = [p for p in passes if p["clear"] and p["rate"] > CONFIG["nothing"]]
    x = [in_usual_wind(p["rate"], p["wind"]) for p in real]
    chance = {}
    for name, c in curves.items():
        q = np.array(c["draws"])
        here = [name == "both" or p["site"] == name for p in real]
        says = Curve([0.0], [1]).chance(q, x).mean(0)
        chance[name] = [
            float(s) if h else None for s, h in zip(says, here, strict=True)
        ]
    for p, s, t in zip(
        real, chance["both"], zip(*[chance[n] for n in lines], strict=True), strict=True
    ):
        p["says"], p["says_site"] = s, next(v for v in t if v is not None)
    out = dict(
        line=lines,
        quiet={
            n: dict(
                pictures=len(e[0]),
                pad=np.round(e[1], 2).tolist(),
                pad_false=int((np.array(e[1]) > lines[n]).sum()),
                places=len(e[2]),
            )
            for n, e in empty.items()
        },
        implants=dict(
            rate=table.rate.round(0).tolist(),
            wind=table.wind.round(2).tolist(),
            seen=(table.strongest > table.site.map(lines)).astype(int).tolist(),
            ground=int((~hidden).sum()),
        ),
        curves=curves,
        passes=passes,
        real=dict(
            passes=len(real),
            seen=sum(p["seen"] for p in real),
            expects=sum(p["says"] for p in real),
            expects_site=sum(p["says_site"] for p in real),
            teams=sum(p["teams"] for p in real),
            teams_saw=sum(p["teams_saw"] for p in real),
        ),
        shift=shifted(curves["both"], real, rng),
        alone=free(x, [p["seen"] for p in real], rng),
        teams=teams(real, rng),
        finds_only=finds_only(),
        design=design(rng),
    )
    (HERE / "fits/metered.json").write_text(json.dumps(out, allow_nan=False))
    print(lines, out["quiet"])
    for n, c in curves.items():
        print(n, c["leaks"], c["seen"], c["half"], c["slope"], c["power"])
    for p in passes:
        print({k: v for k, v in p.items() if k not in ("map", "light")})
    print(out["real"], out["alone"]["half"], out["alone"]["slope"])
    print(out["teams"]["half"], out["teams"]["slope"])
    print(
        {
            k: v
            for k, v in out["shift"].items()
            if k not in ("tries", "density", "draws")
        }
    )
    print(*out["finds_only"]["rows"], *out["design"], sep="\n")
