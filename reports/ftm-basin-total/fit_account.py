"""The numbers of tutorial 29.1: the account of the New Mexico part of the Permian in three
lines, with errors that the lines share, and what happens when two lines overlap."""

import json

import jax.numpy as jnp
import numpy as np
from flights import (
    CELL,
    CONFIG as FLIGHTS,
    chance,
    curves,
    filled,
    looks_by_day,
    middle_line,
    numbers,
    read_flights,
    spot,
)
from jax.scipy.stats import norm
from plumax.population.fitting import TMTPPPosterior
from plumax.population.marks import LognormalMark
from plumax.population.totals import total_emission
from scipy.optimize import minimize
from scipy.special import expit, logit
from scipy.stats import norm as bell, spearmanr
from spread import NINETY, ranged
from wide import HERE

from geobench.tutorials.settings import read_settings


CONFIG = read_settings(__file__)
CUT = FLIGHTS["cut"]


def half(values):
    """A spread from the 90 % range, which a few wild draws don't move."""
    low, _, high = ranged(values)
    return (high - low) / 2 / NINETY


def survey():
    """The spring of 2024: looks by day and place, and the plumes inside the box."""
    strips, p = (read_flights()["survey"][k] for k in ("strips", "plumes"))
    days, looks, at, day = looks_by_day(strips, p)
    *_, there = spot(p["lat"], p["lon"])
    there &= at.sum(0) > 0
    rate, wind, known = filled(p)
    return dict(
        days=days,
        looks=looks,
        at=at[:, there],  # looks at each plume's place, by day
        day=day[there],
        rate=rate[there],
        doubt=numbers(p["doubt"])[there],
        wind=wind[there],
        known=known[there],
        lat=np.array(p["lat"])[there],
        lon=np.array(p["lon"])[there],
    )


def lines(s, told, line, drawn=None, off=1.0):
    """What was seen above the cut, what was missed there, t/h, and the number of leaks
    above it that are on at one moment. `told` is the rate that the plane reports, which
    the curve of the chance was learned with, and `off` the truth over it. `drawn` says
    how often each day counts: what those days saw then stands for the whole box, by the
    area that they covered."""
    rate = told * off
    use = rate >= CUT
    shut = 1 / chance(told[use], s["wind"][use], line) - 1
    part = np.stack([rate[use] / 1e3, rate[use] / 1e3 * shut, 1 + shut])
    if drawn is None:
        return (part / s["at"].sum(0)[use]).sum(1)
    n = np.maximum(drawn @ s["at"][:, use], 1)
    covered = CELL[np.tensordot(drawn, s["looks"], 1) > 0].sum()
    whole = CELL[s["looks"].sum(0) > 0].sum()
    return (part * drawn[s["day"][use]] / n).sum(1) * whole / covered


def account(s, rng, which=("days", "wind", "curve", "readings", "sites", "scale")):
    """Draws of the three lines. Each source of error can be left out."""
    with np.load(HERE / "data/ground.npz") as held:
        g = {k: held[k] for k in held.files}
    first = int(np.flatnonzero(g["team_edges"] == CUT)[0])
    small = g["team_gas"][:, : first + 1].sum(1)  # the whole Permian, by estimate
    shares = [
        len(g["site_lat"]) / g["team_count"][0].sum(),
        float(g["gas_box"] / g["gas_area"]),
    ]
    cows = sum(float(g[f"list_2020_{k}_box"]) for k in ("cows", "waste", "other"))
    lines_of, middle, many = curves(), middle_line(), len(s["days"])
    known = s["rate"][s["known"]]
    doubt = np.nan_to_num(s["doubt"] / s["rate"], nan=0.0)
    out, days = [], [None] * CONFIG["draws"]
    lean = np.ones(3)
    if "days" in which:
        days = rng.multinomial(many, np.ones(many) / many, CONFIG["draws"]) * 1.0
        # fewer days see mostly the places that were looked at often, which hold more
        # leaks than others: only the scatter of the days counts, not this lean
        again = [lines(s, s["rate"], middle, d) for d in days]
        lean = lines(s, s["rate"], middle) / np.median(again, axis=0)
    for drawn in days:
        factor = np.ones(many)
        if "wind" in which:
            shared, own = CONFIG["shared_wind"], CONFIG["day_wind"]
            factor = np.exp(
                shared * rng.standard_normal()
                - shared**2 / 2
                + rng.normal(-(own**2) / 2, own, many)
            )
        # a stronger wind makes every leak larger, seen or missed
        told, off = s["rate"].copy(), factor[s["day"]]
        if "readings" in which:
            told[~s["known"]] = rng.choice(known, (~s["known"]).sum())
            off = off * np.exp(rng.normal(-doubt / 2, 1) * doubt)
        line = middle
        if "curve" in which:
            k = rng.integers(len(lines_of["half"]))
            line = {n: v[k] for n, v in lines_of.items()}
        seen, missed, count = lean * lines(s, told, line, drawn, off)
        share = rng.uniform(*shares) if "scale" in which else np.mean(shares)
        sites = rng.choice(small) if "sites" in which else small.mean()
        out.append([seen, missed, sites * share, cows, count])
    return np.array(out), shares, small, g


def fitted(s):
    """The same plumes through plumax's `total_emission`: a lognormal law of sizes above
    the cut, and the leaks that are on at one moment as events of an hour."""
    line = middle_line()
    _, _, count = lines(s, s["rate"], line)
    use = s["rate"] >= CUT
    weight = 1 / s["at"].sum(0)[use] / chance(s["rate"][use], s["wind"][use], line)
    logs = np.log(s["rate"][use])

    def miss(q):
        mu, sigma = q[0], np.exp(q[1])
        law = bell.logpdf(logs, mu, sigma) - bell.logsf(np.log(CUT), mu, sigma)
        return -(weight * law).sum() / weight.sum()

    mu, blur = minimize(miss, [5.5, -0.3], method="Nelder-Mead").x
    sigma = float(np.exp(blur))
    above = bell.sf((np.log(CUT) - mu) / sigma)
    wind = np.median(s["wind"])

    def log_pod(rate):
        need = line["half"] + line["power"] * np.log(wind / FLIGHTS["wind"])
        return jnp.log(expit(line["ceiling"])) + norm.logcdf(
            (jnp.log(rate) - need) / np.exp(line["blur"])
        )

    samples = {
        "lambda_0": jnp.array(
            [count / above * 24.0]
        ),  # events a day, each an hour long
        "mark.mu": jnp.array([mu]),
        "mark.sigma": jnp.array([sigma]),
    }
    total = total_emission(
        TMTPPPosterior("constant", LognormalMark(), samples),
        horizon=(0.0, 1.0),
        event_duration=1.0,
        log_pod=log_pod,
        q_min=CUT,
        q_max=CONFIG["largest"],
        n_nodes=CONFIG["nodes"],
    )
    day = 24e3  # kg in a day to t/h
    return dict(
        mu=float(mu),
        sigma=sigma,
        count=float(count),
        detected=float(total.detected_kg[0]) / day,
        missing=float(total.missing_kg[0]) / day,
        total=float(total.samples_kg[0]) / day,
    )


def other(s, seen):
    """The large leaks with the curve of chapter 28, which is for the real size of a leak
    and takes the readings as right in the middle, not on average."""
    c, line = CONFIG["other"], middle_line()
    line |= dict(half=np.log(c["half"]), power=c["power"], ceiling=logit(c["best"]))
    _, missed, _ = lines(s, s["rate"], line)
    high = np.exp(np.log(c["misread"]) ** 2 / 2)
    return dict(
        missed=float(missed), high=float(high), total=float((seen + missed) / high)
    )


def misread(rng):
    """A made field whose readings are off: the chance goes with the leak itself, and we
    count with its reading. The account over the truth, above the cut."""
    c, line = CONFIG["simple"], middle_line()
    spread = np.log(c["reading"])
    out = []
    for _ in range(c["games"]):
        true = np.exp(rng.normal(c["mean"], c["spread"], c["leaks"]))
        told = true[:, None] * np.exp(
            rng.normal(-(spread**2) / 2, spread, (c["leaks"], c["looks"]))
        )
        wind = np.full(told.shape, FLIGHTS["wind"])
        saw = rng.uniform(size=told.shape) < chance(true[:, None], wind, line)
        use = saw & (told >= CUT)
        whole = (told * use / chance(told, wind, line)).sum() / c["looks"]
        out.append(whole / true[true >= CUT].sum())
    return ranged(out)


def main():
    rng = np.random.default_rng(CONFIG["seed"])
    s = survey()
    draws, shares, small, g = account(s, rng)
    plain = lines(s, s["rate"], middle_line())
    whole = draws[:, :4].sum(1)
    n = s["at"].sum(0)
    edges = [0, 50, 100, 200, 500, 1000, 1e9]
    size = np.digitize(s["rate"], edges) - 1
    weight = 1 / chance(s["rate"], s["wind"], middle_line())
    part = s["rate"] / n / 1e3
    alone = {}
    for name in ("days", "wind", "curve", "readings", "sites", "scale"):
        lone = account(s, rng, (name,))[0]
        alone[name] = dict(
            total=ranged(lone[:, :4].sum(1)), spread=half(lone[:, :4].sum(1))
        )
    first = int(np.flatnonzero(g["team_edges"] == CUT)[0])
    teams = g["team_gas"].sum(1).mean()
    middle_share = float(np.mean(shares))
    below = s["rate"] < CUT
    out = dict(
        plumes=len(s["rate"]),
        unsized=int((~s["known"]).sum()),
        filled=float(part[~s["known"] & (s["rate"] >= CUT)].sum()),
        days=len(s["days"]),
        looks=float((s["looks"].sum(0) * CELL).sum() / CELL.sum()),
        covered=float(CELL[s["looks"].sum(0) > 0].sum() / CELL.sum()),
        area=float(CELL.sum()),
        plain=dict(seen=plain[0], missed=plain[1], count=plain[2]),
        seen_all=float(part.sum()),
        seen_below=float(part[below].sum()),
        by_size=[
            dict(
                low=edges[k],
                plumes=int((size == k).sum()),
                seen=float(part[size == k].sum()),
                whole=float((part * weight)[size == k].sum()),
                on=float((1 / n)[size == k].sum()),
            )
            for k in range(len(edges) - 1)
        ],
        lines=dict(
            seen=ranged(draws[:, 0]),
            missed=ranged(draws[:, 1]),
            small=ranged(draws[:, 2]),
            cows=float(draws[0, 3]),
            count=ranged(draws[:, 4]),
            total=ranged(whole),
        ),
        mean=[float(v) for v in draws[:, :4].mean(0)],
        spreads=[half(v) for v in draws[:, :3].T],
        # adding the errors as if the lines had nothing in common
        joint=half(whole),
        apart=half(sum(rng.permutation(v) for v in draws[:, :4].T)),
        alike=float(spearmanr(draws[:, 0], draws[:, 1]).statistic),
        cloud=np.round(draws[:400, :3], 1).tolist(),
        histogram=dict(
            edges=[0, 300, 60],
            count=np.histogram(whole, np.linspace(0, 300, 61))[0].tolist(),
        ),
        alone=alone,
        teams=dict(
            whole=float(teams),
            below=float(small.mean()),
            above=float(teams - small.mean()),
            sites=int(g["team_count"][0].sum()),
            ours=len(g["site_lat"]),
            shares=shares,
            by_size=g["team_gas"].mean(0).tolist(),
            count=g["team_count"].mean(0).tolist(),
            edges=g["team_edges"].tolist(),
            first=first,
        ),
        # three ways to count something twice, or not at all
        wrong=dict(
            both=float(part.sum() + plain[1] + teams * middle_share + draws[0, 3]),
            seen_only=float(part.sum()),
            no_small=float(plain[0] + plain[1] + draws[0, 3]),
            teams_only=float(teams * middle_share + draws[0, 3]),
        ),
        fitted=fitted(s),
        misread=misread(rng),
        other=other(s, plain[0]),
        map=dict(
            lat=np.round(s["lat"], 3).tolist(),
            lon=np.round(s["lon"], 3).tolist(),
            rate=np.round(s["rate"]).tolist(),
            looks=n.astype(int).tolist(),
        ),
        plants=dict(
            lat=np.round(np.r_[g["compressor_lat"], g["plant_lat"]], 3).tolist(),
            lon=np.round(np.r_[g["compressor_lon"], g["plant_lon"]], 3).tolist(),
        ),
    )
    (HERE / "fits/account.json").write_text(json.dumps(out))


if __name__ == "__main__":
    main()
