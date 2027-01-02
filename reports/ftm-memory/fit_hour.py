"""Tutorial 27.1: leaks by the hour of the day and by the season, and what a satellite that
always comes at the same hour makes of them."""

import numpy as np
from landfills import all_looks
from site_record import DAY, TAILS, covered, load, save

from geobench.tutorials.settings import read_settings


CONFIG = read_settings(__file__)
BINS = CONFIG["bins"]


def waves(turns):
    """One, a cosine and a sine of so many turns."""
    return np.stack(
        [np.ones_like(turns), np.cos(2 * np.pi * turns), np.sin(2 * np.pi * turns)]
    )


def by_hour(site, on, rng):
    """The share of the minutes with a leak in each hour of the clock, redrawn by days, and
    a wave fitted through it."""
    n = len(on) // DAY * DAY
    first = int(np.round(site["hour"][0] * 60))
    # the record begins at some minute of the day: turn each row so that hour 0 comes first
    whole = np.roll(on, first)[DAY:n].reshape(-1, BINS, DAY // BINS).mean(2)
    hours = (np.arange(BINS) + 0.5) / BINS
    fit = lambda share: np.linalg.solve(
        waves(hours) @ waves(hours).T, waves(hours) @ share.T
    )
    drawn = whole[rng.integers(len(whole), size=(CONFIG["draws"], len(whole)))].mean(1)

    def wave(share):
        """The mean, the height over the mean, and the hour of the peak."""
        mean, cosine, sine = fit(share)
        peak = np.arctan2(sine, cosine) / (2 * np.pi) * 24
        return mean, np.hypot(cosine, sine) / mean, peak % 24

    mean, tall, peak = wave(whole.mean(0))
    _, talls, peaks = wave(drawn)
    return dict(
        days=len(whole),
        share=whole.mean(0),
        ends=np.quantile(drawn, TAILS, axis=0),
        mean=mean,
        tall=tall,
        tall_ends=np.quantile(talls, TAILS),
        peak=peak,
        peak_ends=(peak + np.quantile((peaks - peak + 12) % 24 - 12, TAILS)) % 24,
    ), whole


def one_site(rng):
    site = load()
    n = len(site["on"])
    out = {"all": None}
    out["all"], whole = by_hour(site, site["on"], rng)
    out["strong"], strong = [], []
    for least in CONFIG["strong"]:
        keep = site["rate"] >= least  # a leak without a rate isn't kept
        on = covered(n, site["first"][keep], site["last"][keep])
        strong.append(on)
        out["strong"].append(
            dict(least=least, leaks=keep.sum(), **by_hour(site, on, rng)[0])
        )
    # are the strongest leaks the working week's?
    low, high = CONFIG["morning"]
    weekday = (
        (site["start"] / 3600 - site["behind"] + np.arange(n) / 60) // 24 + 3
    ) % 7  # 1 January 1970 was a Thursday
    morning = (site["hour"] >= low) & (site["hour"] < high)
    out["morning"] = dict(
        hours=[low, high],
        week=on[morning & (weekday < 5)].mean(),
        weekend=on[morning & (weekday >= 5)].mean(),
    )
    # what a satellite with a perfect eye would report from each orbit
    at = lambda h: whole[:, int(h)]
    out["passes"] = {}
    drawn = rng.integers(len(whole), size=(CONFIG["draws"], len(whole)))
    for name, hours in CONFIG["passes"].items():
        days = np.mean([at(h) for h in hours], 0)
        out["passes"][name] = dict(
            hours=hours, share=days.mean(), ends=np.quantile(days[drawn].mean(1), TAILS)
        )
    out["truth"] = dict(
        share=whole.mean(), ends=np.quantile(whole.mean(1)[drawn].mean(1), TAILS)
    )
    # every pair of a mean and a height of the wave that gives the share of the one hour
    one, peak = out["passes"]["one"], out["all"]["peak"]
    tall = np.linspace(0, 1, CONFIG["amplitudes"])
    mean = one["share"] / (1 + tall * np.cos(2 * np.pi * (one["hours"][0] - peak) / 24))
    can = mean * (1 + tall) <= 1  # no hour can be on for more than all of its time
    out["pairs"] = dict(tall=tall[can], mean=mean[can])
    # the record's own share at a given hour of the Sun
    sun = (site["hour"] + site["behind"] + CONFIG["east"] / 15) % 24
    near = np.abs(sun - CONFIG["sun"]) < CONFIG["near"]
    out["sun"] = dict(
        clock=site["hour"][near].mean(),
        all=site["on"][near].mean(),
        share=[
            dict(least=s["least"], share=on[near].mean())
            for s, on in zip(out["strong"], strong, strict=True)
        ],
    )
    # what the sensors read at night and in the afternoon, and how often they can see
    out["sees"] = {
        name: site["sees"][:, (site["hour"] >= a) & (site["hour"] < b)].mean(1)
        for name, (a, b) in CONFIG["halves"].items()
    }
    # the same leak, as the sensors would read it: one week of the model's own plumes
    week = slice(
        int(site["week_first"]), int(site["week_first"]) + site["week_signal"].shape[1]
    )
    hour = site["hour"][week].astype(int)
    mean = lambda v: np.array([v[..., hour == h].mean(-1) for h in range(BINS)])
    signal = mean(site["week_signal"])
    out["air"] = dict(
        signal=(signal / signal.mean(0)).mean(
            1
        ),  # of the day's mean, over the machines
        wind=mean(site["week_wind"]),
    )
    of = site["hour"][site["first"]]
    rate = [site["rate"][(of >= a) & (of < a + 6)] for a in range(0, 24, 6)]
    out["rates"] = [
        dict(
            first=6 * k, middle=np.nanmedian(r), leaks=len(r), unknown=np.isnan(r).sum()
        )
        for k, r in enumerate(rate)
    ]
    return out


def landfills(rng):
    """How the rate of a landfill goes with the season and with the half of the day, each
    landfill against its own mean, and redrawn by landfills."""
    c, looks = CONFIG["landfills"], all_looks()
    late = looks.sun > c["noon"]
    clock = [
        dict(hour=h, looks=int(m.sum()), seen=looks.seen[m].mean())
        for h in range(24)
        if (m := looks.sun.astype(int) == h).any()
    ]
    far = looks.lat.abs() > c["tropics"]
    use = looks[looks.seen & far & (looks.wind > 0)]
    year = use.when.dt.day_of_year / 365.25 + np.where(use.lat < 0, c["hemisphere"], 0)
    site = use.site.to_numpy()
    own = lambda v: (
        v
        - np.array([v[site == s].mean(0) for s in np.unique(site)])[
            np.searchsorted(np.unique(site), site)
        ]
    )
    X = own(
        np.stack(
            [
                np.cos(2 * np.pi * year),
                np.sin(2 * np.pi * year),
                late[use.index].astype(float),
                np.log(use.wind / c["wind"]),
            ],
            1,
        )
    )
    y = own(np.log(use.rate.to_numpy()))
    at = {s: np.flatnonzero(site == s) for s in np.unique(site)}
    names = np.array(list(at))
    solve = lambda i: np.linalg.lstsq(X[i], y[i], rcond=None)[0]
    best = solve(slice(None))
    drawn = np.array(
        [
            solve(np.concatenate([at[s] for s in rng.choice(names, len(names))]))
            for _ in range(CONFIG["draws"])
        ]
    )
    left = y - X[:, 2:] @ best[2:]
    month = ((year % 1) * c["months"]).astype(int).to_numpy()
    monthly = np.array([left[month == m].mean() for m in range(c["months"])])
    spread = np.array(
        [
            left[month == m].std(ddof=1) / np.sqrt((month == m).sum())
            for m in range(c["months"])
        ]
    )
    tall, talls = np.hypot(*best[:2]), np.hypot(drawn[:, 0], drawn[:, 1])
    grid = np.arange(0, 1.001, 0.02)
    curve = lambda b: (
        np.cos(2 * np.pi * grid) * b[..., [0]] + np.sin(2 * np.pi * grid) * b[..., [1]]
    )
    return dict(
        looks=len(looks),
        sites=looks.site.nunique(),
        seen=looks.seen.mean(),
        clock=clock,
        early=int((~late).sum()),
        late=int(late.sum()),
        used=len(use),
        used_sites=len(names),
        tall=tall,
        tall_ends=np.quantile(talls, TAILS),
        winter=best[0],
        winter_ends=np.quantile(
            drawn[:, 0], TAILS
        ),  # the part of the wave that peaks on 1 January
        peak_day=(np.arctan2(best[1], best[0]) / (2 * np.pi) * 365.25) % 365.25,
        afternoon=best[2],
        afternoon_ends=np.quantile(drawn[:, 2], TAILS),
        wind=best[3],
        wind_ends=np.quantile(drawn[:, 3], TAILS),
        months=dict(
            mean=monthly, error=spread, looks=np.bincount(month, minlength=c["months"])
        ),
        curve=dict(
            year=grid, mean=curve(best), ends=np.quantile(curve(drawn), TAILS, axis=0)
        ),
        left=(y - X @ best).std(),
    )


if __name__ == "__main__":
    rng = np.random.default_rng(CONFIG["seed"])
    save("hour", dict(site=one_site(rng), landfills=landfills(rng)))
