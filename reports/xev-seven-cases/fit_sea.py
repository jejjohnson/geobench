"""Tutorial 24.3: the marine heatwaves of the Mediterranean, how many and how long, and what a warmer sea alone does to both. Writes `fits/sea.json` and `fits/sea.npz`."""

import numpy as np
from cases import ENDS, HERE, save, three
from maps import YEARS, warming
from sea import CONFIG as SEA
from sea import dates, record, spells, usual, yearly

from geobench.tutorials.settings import read_settings
from geobench.tutorials.weighted import weighted_draws


CONFIG = read_settings(__file__)
SHIFTS = np.linspace(*CONFIG["shifts"][:2], CONFIG["shifts"][2])


def line_in(x, values):
    """The height at zero and the slope of a straight line through yearly values, (…) each."""
    from_mean = x - x.mean()
    slope = from_mean @ (values - values.mean(0)) / (from_mean @ from_mean)
    return values.mean(0) - slope * x.mean(), slope


def moved(weather, room, year):
    """The experiment: the same weather in a sea that is `shift` warmer. How many heatwaves start and how many days they cover, (shift, year of the weather)."""
    return np.array(
        [yearly(spells(weather + s > room), year) for s in SHIFTS]
    ).transpose(1, 0, 2)


def at_shift(table, shift):
    """A table of `moved` read between its shifts, for each year of the weather. (shift, year)"""
    k = np.clip(np.searchsorted(SHIFTS, shift) - 1, 0, len(SHIFTS) - 2)
    part = np.clip((shift - SHIFTS[k]) / (SHIFTS[k + 1] - SHIFTS[k]), 0, 1)[..., None]
    return (1 - part) * table[k] + part * table[k + 1]


def two_rates(events, year, x, rng, waits=True):
    """How often a heatwave starts on a free day, and how long it lasts: both change with the globe.

    Starts are Poisson with exp(a + b x) on each day that isn't in a heatwave, and a
    length beyond the shortest one is exponential with the mean exp(c + d x). Without
    `waits` every day of the year counts as free, which is the plain Poisson rate.
    """
    prior = CONFIG["prior"]
    inside = np.zeros(len(year), bool)
    for first, after in events:
        inside[first:after] = True
    years = np.unique(year)
    free = np.array([(~inside[year == y] | (not waits)).sum() for y in years])
    n = np.array([(year[events[:, 0]] == y).sum() for y in years])
    more = events[:, 1] - events[:, 0] - SEA["days"] + CONFIG["half"]
    when = np.searchsorted(years, year[events[:, 0]])

    def normal(v, name):
        return -0.5 * ((v - prior[name][0]) / prior[name][1]) ** 2

    def starts(q):
        log = q[:, :1] + q[:, 1:] * x
        fit = (n * log - free * np.exp(log)).sum(1)
        return fit + normal(q[:, 0], "level") + normal(q[:, 1], "slope")

    def lengths(q):
        log = q[:, :1] + q[:, 1:] * x[when]
        fit = -(log + more * np.exp(-log)).sum(1)
        return fit + normal(q[:, 0], "length") + normal(q[:, 1], "stretch")

    out = []
    for density, first in (
        (starts, np.log(n.sum() / free.sum())),
        (lengths, np.log(more.mean())),
    ):
        # the wide first round finds the hill, and the later ones close in on it
        draws, worth = weighted_draws(
            density,
            [first, 0.0],
            np.diag(CONFIG["guess"]) ** 2,
            rng,
            proposed=CONFIG["proposed"],
            kept=CONFIG["draws"],
        )
        out += [draws, worth]
    return out


def by_two_rates(rate, length, x):
    """Starts and days in heatwaves a year, if one phase follows the other for ever."""
    free = np.exp(-(rate[:, :1] + rate[:, 1:] * x))
    lasts = np.exp(length[:, :1] + length[:, 1:] * x) + SEA["days"]
    return 365.25 / (free + lasts), 365.25 * lasts / (free + lasts)


def forecast(anomaly, room, year, x, rng):
    """Told in the last year of the split: the weather and the slope of the years before, and the globe as it came."""
    known = np.unique(year) <= CONFIG["split"]
    early = year <= CONFIG["split"]
    means = np.array([anomaly[year == y].mean() for y in np.unique(year)])
    level, slope = line_in(x[known], means[known])
    weather = anomaly[early] - level - slope * x[np.searchsorted(np.unique(year), year[early])]
    starts, days = moved(weather, room[early], year[early])
    left = means[known] - level - slope * x[known]
    wide = np.sqrt((left**2).sum() / (known.sum() - 2))
    wide /= np.sqrt(((x[known] - x[known].mean()) ** 2).sum())
    slopes = slope + wide * rng.standard_t(known.sum() - 2, CONFIG["draws"])
    middle = level + slope * x[known].mean()
    shifts = middle + slopes[:, None] * (x[~known] - x[known].mean())
    pick = rng.integers(0, known.sum(), shifts.shape)
    out = {}
    for name, table in (("starts", starts), ("days", days)):
        read = at_shift(table, np.maximum(shifts, SHIFTS[0]))
        out[name] = np.take_along_axis(read, pick[..., None], -1)[..., 0]
    return out, slope, wide


def summed(draws, came, name):
    """A forecast of the hidden years against what came: the total, and how many years fall in their range."""
    low, high = np.quantile(draws, ENDS[1:], axis=0)
    return {
        name: dict(
            total=three(draws.sum(1)),
            came=int(came.sum()),
            held=int(((low <= came) & (came <= high)).sum()),
            years=len(came),
            off=float(np.abs(np.median(draws, 0) - came).mean()),
        )
    }


def everywhere(sst, line, mean, when, x):
    """Each cell by itself: its slope, and its heatwaves in the last years with and without its warming."""
    year = when.year.to_numpy()
    years = np.unique(year)
    date = dates(when)
    anomaly = sst - mean[date]
    means = np.array([anomaly[year == y].mean(0) for y in years])
    _, slope = line_in(x, means)
    old = (years >= SEA["baseline"][0]) & (years <= SEA["baseline"][1])
    rise = (x - x[old].mean())[np.searchsorted(years, year)]
    room = line[date] - mean[date]
    late = years >= CONFIG["recent"]
    out = {k: np.zeros(sst.shape[1], "f4") for k in ("starts", "days", "days_still", "starts_old", "days_old")}
    hot, still = anomaly > room, anomaly - rise[:, None] * slope > room
    for j in range(sst.shape[1]):
        s, d = yearly(spells(hot[:, j]), year)
        out["starts"][j], out["days"][j] = s[late].mean(), d[late].mean()
        out["starts_old"][j], out["days_old"][j] = s[old].mean(), d[old].mean()
        out["days_still"][j] = yearly(spells(still[:, j]), year)[1][late].mean()
    return out | dict(slope=slope.astype("f4"))


if __name__ == "__main__":
    rng = np.random.default_rng(CONFIG["seed"])
    sst, when, lat, lon = record()
    year = when.year.to_numpy()
    years = np.unique(year)
    x = warming()[np.searchsorted(YEARS, years)]
    size = np.cos(np.radians(lat))
    whole = sst @ (size / size.sum()).astype("f4")
    mean, line = usual(whole, when)
    date = dates(when)
    anomaly, room = whole - mean[date], line[date] - mean[date]
    events = spells(anomaly > room)
    starts, days = yearly(events, year)

    # the warming of the sea with the globe, and the weather that is left
    means = np.array([anomaly[year == y].mean() for y in years])
    level, slope = line_in(x, means)
    old = (years >= SEA["baseline"][0]) & (years <= SEA["baseline"][1])
    of_day = np.searchsorted(years, year)
    weather = anomaly - level - slope * x[of_day]
    moved_starts, moved_days = moved(weather, room, year)
    again = rng.integers(0, len(years), (CONFIG["redrawn"], len(years)))
    spread_starts = np.array([three(t[again].mean(1)) for t in moved_starts])
    spread_days = np.array([three(t[again].mean(1)) for t in moved_days])
    top = moved_starts[:, again].mean(-1).argmax(0)  # the shift with most heatwaves
    shift = level + slope * x

    # two rates that follow the globe
    rate, rate_worth, length, length_worth = two_rates(events, year, x - x.mean(), rng)
    grid = np.linspace(x.min(), CONFIG["globe"][-1], CONFIG["points"])
    by_starts, by_days = by_two_rates(rate, length, grid - x.mean())

    told, early_slope, early_wide = forecast(anomaly, room, year, x, rng)
    hidden = years > CONFIG["split"]
    result = summed(told["starts"], starts[hidden], "starts") | summed(
        told["days"], days[hidden], "days"
    )
    known_x = x[~hidden]
    known = spells((anomaly > room)[year <= CONFIG["split"]])
    until = (known, year[year <= CONFIG["split"]], known_x - known_x.mean(), rng)
    r, _, m, _ = two_rates(*until)
    s, d = by_two_rates(r, m, x[hidden] - known_x.mean())
    plain = two_rates(*until, waits=False)[0]
    plain = 365.25 * np.exp(plain[:, :1] + plain[:, 1:] * (x[hidden] - known_x.mean()))
    rivals = dict(
        rates=dict(starts=three(s.sum(1)), days=three(d.sum(1))),
        plain=dict(starts=three(plain.sum(1))),
        still=dict(
            starts=float(starts[~hidden].mean() * hidden.sum()),
            days=float(days[~hidden].mean() * hidden.sum()),
        ),
    )

    # the famous years, as they were and without the warming
    famous, without = {}, spells(weather + level + slope * x[old].mean() > room)
    calm = weather + level + slope * x[old].mean()
    s0, d0 = yearly(without, year)
    for y in CONFIG["famous"]:
        i, mine = int(y - years[0]), year == y
        famous[str(y)] = dict(
            days=int(days[i]),
            starts=int(starts[i]),
            peak=float(anomaly[mine].max()),
            peak_day=str(when[mine][anomaly[mine].argmax()].date()),
            days_without=int(d0[i]),
            peak_without=float(calm[mine].max()),
            rank_without=int((d0 >= d0[i]).sum()),
        )

    cells = everywhere(sst, *usual(sst, when)[::-1], when, x)
    np.savez_compressed(
        HERE / "fits/sea.npz",
        latitude=lat,
        longitude=lon,
        anomaly=anomaly.astype("f4"),
        room=room.astype("f4"),
        weather=weather.astype("f4"),
        **cells,
    )
    w = size / size.sum()
    future = level + slope * np.array(CONFIG["globe"])
    save(
        "sea",
        years=years.tolist(),
        globe=x.tolist(),
        first_day=str(when[0].date()),
        means=means.tolist(),
        events=events.tolist(),
        starts=starts.tolist(),
        days=days.tolist(),
        longest=[
            int((events[:, 1] - events[:, 0]).max()),
            str(when[events[(events[:, 1] - events[:, 0]).argmax(), 0]].date()),
        ],
        periods=[
            dict(
                first=int(a),
                last=int(b - 1),
                starts=float(starts[(years >= a) & (years < b)].mean()),
                days=float(days[(years >= a) & (years < b)].mean()),
                shift=float(shift[(years >= a) & (years < b)].mean() - shift[old].mean()),
                spread=float(weather[(year >= a) & (year < b)].std()),
            )
            for a, b in zip(
                CONFIG["counts"], [*CONFIG["counts"][1:], years[-1] + 1], strict=True
            )
        ],
        line=dict(level=float(level), slope=float(slope), old=float(shift[old].mean()), now=float(shift[-1])),
        room=[float(room.min()), float(room.mean()), float(room.max())],
        experiment=dict(
            shifts=(SHIFTS - shift[old].mean()).tolist(),
            starts=spread_starts.tolist(),
            days=spread_days.tolist(),
            top=three(SHIFTS[top] - shift[old].mean()),
            ahead=[
                dict(
                    globe=g,
                    shift=float(f - shift[old].mean()),
                    starts=three(at_shift(moved_starts, np.array([f]))[0][again].mean(1)),
                    days=three(at_shift(moved_days, np.array([f]))[0][again].mean(1)),
                )
                for g, f in zip(CONFIG["globe"], future, strict=True)
            ],
        ),
        rates=dict(
            worth=[rate_worth, length_worth],
            start=three(rate[:, 1]),
            length=three(length[:, 1]),
            globe=grid.tolist(),
            starts=three(by_starts),
            days=three(by_days),
        ),
        forecast=dict(
            split=CONFIG["split"],
            slope=[float(early_slope), float(early_wide)],
            starts=three(told["starts"]),
            days=three(told["days"]),
            score=result,
            rivals=rivals,
        ),
        famous=famous,
        cells=dict(
            many=len(lat),
            slope=[float(w @ cells["slope"]), *np.quantile(cells["slope"], ENDS[1:]).tolist()],
            **{k: float(w @ cells[k]) for k in ("starts", "days", "days_still", "starts_old", "days_old")},
            fewer=float(w @ (cells["starts"] < cells["starts_old"])),
        ),
    )
