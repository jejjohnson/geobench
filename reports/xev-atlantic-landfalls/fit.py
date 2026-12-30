"""What a constant rate says about the landfalls: counts, gaps, the long wait. Writes `fits/fit.json`."""

import json

import jax.numpy as jnp
import numpy as np
from pyrox_xtreme.point_processes.primitives import hpp_return_period
from scipy import stats
from storms import (
    ENDS,
    HERE,
    YEAR,
    basin,
    counts,
    dispersion,
    gaps,
    landfalls,
    posterior,
    three,
    to_come,
)

from geobench.tutorials.settings import read_settings


CONFIG = read_settings(__file__)


def long_waits(rate, dates, years, rng):
    """The longest gap of each simulated record, years: a Poisson count for each season, and dates drawn from the real ones."""
    longest = np.zeros(CONFIG["simulated"])
    for i in range(CONFIG["simulated"]):
        n = rng.poisson(rate, years)
        t = np.sort(np.repeat(np.arange(years), n) + rng.choice(dates, n.sum()))
        longest[i] = np.diff(t).max() if t.size > 1 else years
    return longest


def distance(gap, rate):
    """The largest distance between the share of the gaps and the exponential law with a rate."""
    return float(stats.kstest(gap * rate, "expon").statistic)


def of(kind, rng):
    """One kind of landfall: all hurricanes, or the major ones."""
    table = landfalls(kind)
    seasons, n = counts(table)
    N, years = int(n.sum()), len(seasons)
    law, rate = posterior(N, years), N / years
    out = dict(events=N, years=years, rate=three(law), dispersion=float(dispersion(n)))
    drawn = dispersion(rng.poisson(rate, (CONFIG["simulated"], years)))
    out["dispersion_p"] = float((drawn >= out["dispersion"]).mean())
    out["dispersion_range"] = np.quantile(drawn, ENDS[1:]).tolist()
    bars = range(CONFIG["most"] + 1)
    out["seasons_with"] = [int((n == k).sum()) for k in bars]
    out["expected"] = [float(years * stats.poisson.pmf(k, rate)) for k in bars]
    out["none"] = np.exp(-law.ppf(np.array(ENDS)[[0, 2, 1]])).tolist()
    out["next"] = {str(k): three(to_come(N, years, k)) for k in (1, CONFIG["ahead"])}
    out["until"] = {
        str(p): float(hpp_return_period(jnp.asarray(p), jnp.asarray(rate)))
        for p in CONFIG["chances"]
    }

    # gaps, by the calendar and by a clock that runs only when hurricanes come
    day = table.time.dt.dayofyear.to_numpy()
    every = np.sort(landfalls().time.dt.dayofyear.to_numpy())
    share = (np.searchsorted(every, day) + 0.5) / (len(every) + 1)
    wait = {
        "calendar": gaps(table.time),
        "season": np.diff(table.season.to_numpy() + share),
    }
    out["gaps"] = {
        k: dict(
            values=g.tolist(),
            mean=float(g.mean()),
            median=float(np.median(g)),
            under=float((g < 1 / 12).mean()),
            ks=distance(g, rate),
        )
        for k, g in wait.items()
    }
    # what a record with a constant rate does with the same two clocks
    clock, rates = {"calendar": [], "season": []}, []
    for _ in range(CONFIG["simulated"] // 10):
        m = rng.poisson(rate, years)
        rates.append(m.sum() / years)
        start, u = np.repeat(np.arange(years), m), rng.random(m.sum())
        clock["season"].append(np.diff(np.sort(start + u)))
        dates = np.quantile(every, u) / YEAR
        clock["calendar"].append(np.diff(np.sort(start + dates)))
    for k, found in clock.items():
        # each record has a rate of its own, as the real one has
        ks = np.array([distance(g, r) for g, r in zip(found, rates, strict=True)])
        out["gaps"][k]["ks_usual"] = np.quantile(ks, ENDS).tolist()
        out["gaps"][k]["ks_p"] = float((ks >= out["gaps"][k]["ks"]).mean())
    out["exponential_median"] = float(np.log(2) / rate)
    out["exponential_under"] = float(1 - np.exp(-rate / 12))

    # the longest wait
    g = wait["calendar"]
    i, dates = int(g.argmax()), table.time.dt.strftime("%Y-%m-%d").tolist()
    longest = long_waits(rate, day / YEAR, years, rng)
    out["longest"] = dict(
        years=float(g[i]),
        first=dates[i],
        last=dates[i + 1],
        one=float(np.exp(-rate * g[i])),
        some=float((longest >= g[i]).mean()),
        usual=np.quantile(longest, ENDS).tolist(),
    )

    # two halves, and memory
    late = seasons >= CONFIG["halves"]
    first, second = n[~late], n[late]
    ahead = to_come(int(first.sum()), len(first), len(second))
    out["halves"] = dict(
        rates=[three(posterior(int(p.sum()), len(p))) for p in (first, second)],
        counts=[int(p.sum()) for p in (first, second)],
        seasons=[len(first), len(second)],
        predicted=three(ahead),
    )
    out["after"] = {
        "none": [float(n[1:][n[:-1] == 0].mean()), int((n[:-1] == 0).sum())],
        "some": [float(n[1:][n[:-1] > 0].mean()), int((n[:-1] > 0).sum())],
    }
    x = np.linspace(*CONFIG["curve"][:2], int(CONFIG["curve"][2]))
    out["curve"] = dict(x=x.tolist(), left=np.exp(-rate * x).tolist())
    return out


def of_basin(rng):
    """All hurricanes of the ocean since the satellites: a rate that isn't constant."""
    n = basin().loc[CONFIG["basin_from"] :].to_numpy()
    half, many = len(n) // 2, CONFIG["many"]
    drawn = dispersion(rng.poisson(n.mean(), (CONFIG["simulated"], len(n))))
    d = float(dispersion(n))
    bars = range(int(n.max()) + 2)
    return dict(
        seasons=len(n),
        events=int(n.sum()),
        mean=float(n.mean()),
        dispersion=d,
        dispersion_p=float((drawn >= d).mean()),
        halves=[three(posterior(int(p.sum()), len(p))) for p in (n[:half], n[half:])],
        many=[
            int((n >= many).sum()),
            float(len(n) * stats.poisson.sf(many - 1, n.mean())),
        ],
        seasons_with=[int((n == k).sum()) for k in bars],
        expected=[float(len(n) * stats.poisson.pmf(k, n.mean())) for k in bars],
    )


if __name__ == "__main__":
    rng = np.random.default_rng(CONFIG["seed"])
    out = {kind: of(kind, rng) for kind in ("all", "major")}
    out["basin"] = of_basin(rng)
    (HERE / "fits/fit.json").write_text(json.dumps(out, indent=1))
