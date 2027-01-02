"""The numbers of tutorial 30.6: a gas site watched by the minute for 71 days, and what a
satellite's snapshots tell of its day, its season and its year."""

import json
import sys

import numpy as np
from field import HERE

from geobench.tutorials.settings import read_settings


sys.path.insert(0, str(HERE.parent / "ftm-memory"))
from site_record import DAY, load


CONFIG = read_settings(__file__)
SPAN = CONFIG["range"]
# the minute of the site's day at which the satellite comes: the Sun's time as the clock has it
PASS = round((CONFIG["overpass"] - 12 + CONFIG["noon"]) * 60)


def by_minute(site):
    """The site's gas in each minute, kg/h, and each leak's rate and length. A leak whose
    rate isn't known, or only within a huge factor, gets the middle of its machine's others."""
    rate = site["rate"].copy()
    rate[site["high"] > CONFIG["vague"] * site["low"]] = np.nan
    for k in np.unique(site["source"]):
        mine = site["source"] == k
        rate[mine & np.isnan(rate)] = np.nanmedian(rate[mine])
    n = len(site["reading"])
    steps = np.zeros(n + 1)
    np.add.at(steps, site["first"], rate)
    np.add.at(steps, site["last"] + 1, -rate)
    return np.maximum(steps.cumsum()[:-1], 0), rate, site["last"] - site["first"] + 1


def spread(values, truth):
    """The 5, 50 and 95 % points over the truth, and the typical miss."""
    r = np.asarray(values) / truth
    return [*np.quantile(r, SPAN).tolist(), float(np.sqrt(np.mean((r - 1) ** 2)))]


def snapshots(gas, hour, rng):
    """The mean of some looks over the true mean: at any minute, at the satellite's hour on
    days drawn at random, and on days in a row."""
    truth, out = gas.mean(), []
    at = np.flatnonzero(np.abs(hour - PASS / 60) < 1 / 120)
    days = gas[at]
    for n in CONFIG["looks"]:
        any_ = gas[rng.integers(0, len(gas), (CONFIG["draws"], n))].mean(1)
        same = days[rng.integers(0, len(days), (CONFIG["draws"], n))].mean(1)
        out.append(dict(n=n, any=spread(any_, truth), same=spread(same, truth)))
    return out, days


def averages(gas):
    """How far the mean of one stretch of time is off the whole record's, and what it
    would be if every minute were its own."""
    truth, out = gas.mean(), []
    for m in CONFIG["stretches"]:
        cut = gas[: len(gas) // m * m].reshape(-1, m).mean(1)
        out.append(
            [m / 60, float(cut.std() / truth), float(gas.std() / truth / np.sqrt(m))]
        )
    return out


def many_sites(gas, rng):
    """One snapshot of a basin of some such sites, each at its own place in the record: at
    its own hour (any), or all at the satellite's hour."""
    truth, out = gas.mean(), []
    days = len(gas) // DAY
    one_day = gas[: days * DAY].reshape(days, DAY)
    hour = PASS
    for n in CONFIG["sites"]:
        any_ = gas[rng.integers(0, len(gas), (CONFIG["few"], n))].mean(1)
        same = one_day[rng.integers(0, days, (CONFIG["few"], n)), hour].mean(1)
        # and the basin as a whole has good and bad seasons, which no count of sites cures
        season = np.exp(rng.normal(0, CONFIG["season"], CONFIG["few"]) - CONFIG["season"] ** 2 / 2)  # fmt: skip
        out.append(dict(n=n, any=spread(any_, truth), same=spread(same, truth), season=spread(any_ * season, truth)))  # fmt: skip
    return out


def year(gas, rng):
    """A year made of the record's own weeks, and the mass that some days of looks tell."""
    size = CONFIG["block"] * DAY
    weeks = len(gas) - size
    n = CONFIG["days"] // CONFIG["block"]
    daily = gas[: len(gas) // DAY * DAY].reshape(-1, DAY)
    minute = PASS

    def rhythm(weeks):
        """The gas in the hour of the pass over the mean, in some weeks of the record."""
        shape = np.concatenate([daily[a : a + CONFIG["block"]] for a in weeks]).mean(0)
        return shape.reshape(24, 60).mean(1)[minute // 60] / shape.mean()

    hour = daily.mean(0).reshape(24, 60).mean(1)[minute // 60] / daily.mean()
    many = len(daily) // CONFIG["block"]  # weeks in the record
    others = [rhythm(rng.integers(0, len(daily) - CONFIG["block"], many)) for _ in range(CONFIG["years"])]  # fmt: skip
    out = []
    for gap in CONFIG["gaps"]:
        told, mended, sure = [], [], []
        for other in others:
            made = np.concatenate([gas[a : a + size] for a in rng.integers(0, weeks // DAY, n) * DAY])  # fmt: skip
            clear = rng.random(n * CONFIG["block"]) < CONFIG["clear"]
            days = np.arange(rng.integers(gap), n * CONFIG["block"], gap)
            days = days[clear[days]]
            if not len(days):
                continue
            look = made[days * DAY + minute].mean()
            told.append(look / made.mean())
            # the rhythm comes from weeks like these, not from this year
            mended.append(look / other / made.mean())
            sure.append(look / hour / made.mean())
        out.append(dict(gap=gap, looks=CONFIG["clear"] * n * CONFIG["block"] / gap, raw=spread(told, 1), mended=spread(mended, 1), sure=spread(sure, 1)))  # fmt: skip
    return dict(
        rows=out,
        hour=float(hour),
        hour_range=np.quantile(others, SPAN).tolist(),
        mass=float(gas.mean() * 8760 / 1e3),
    )


if __name__ == "__main__":
    site = load()
    rng = np.random.default_rng(CONFIG["seed"])
    gas, rate, minutes = by_minute(site)
    mass = rate * minutes / 60
    order = np.argsort(-mass)
    top = mass[order].cumsum() / mass.sum()
    looks, days = snapshots(gas, site["hour"], rng)
    whole = gas[int(np.argmin(site["hour"][:DAY])) :]  # from the first midnight on
    daily = whole[: len(whole) // DAY * DAY].reshape(-1, DAY)
    clock = np.array([gas[(site["hour"] >= h) & (site["hour"] < h + 1)].mean() for h in range(24)])  # fmt: skip
    week = slice(CONFIG["shown"] * DAY, (CONFIG["shown"] + 7) * DAY)
    vague = np.flatnonzero(site["high"] > CONFIG["vague"] * site["low"])
    worst = vague[np.argmax(site["rate"][vague])]
    numbers = dict(
        vague=dict(count=len(vague), **{k: float(site[k][worst]) for k in ("rate", "low", "high")}, mass=float(site["rate"][worst] * minutes[worst] / 60), rest=float(mass.sum())),
        pass_at=PASS / 60, leaks=len(rate), known=int(np.isfinite(site["rate"]).sum()), days=len(gas) / DAY,
        mean=float(gas.mean()), on=float((gas > 0).mean()), peak=float(gas.max()),
        top=[float(top[round(s * len(top)) - 1]) for s in CONFIG["shares"]],
        half=int((top < 0.5).sum() + 1), pareto=top.tolist(),
        zero=float((days == 0).mean()), at_pass=float(days.mean()), snaps=days.tolist(),
        longest=float(minutes.max() / 60), middle=float(np.median(minutes)),
        daily=daily.mean(1).tolist(), clock=clock.tolist(),
        week=whole[week].reshape(-1, 10).mean(1).round(3).tolist(),
        looks=looks, averages=averages(gas), sites=many_sites(whole, rng), year=year(whole, rng),
    )  # fmt: skip
    (HERE / "fits/year.json").write_text(json.dumps(numbers))
