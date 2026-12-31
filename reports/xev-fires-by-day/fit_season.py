"""Tutorial 24.7: a fire season as a whole. How many fires will it bring, told on the first day of each of its months, where do ten teams go each morning, and how many hectares can it burn? The numbers of every forecast are learnt from earlier years. A few choices of chapter 22 had seen more: the width of the map, the running mean and the kind of size law were chosen on 2001 to 2010, and the running means of rain and thirst were compared with others on 2011 to 2015. Writes `fits/season.json` and `fits/season.npz`.

pixi run dvc repro reports/xev-fires-by-day/dvc.yaml:fit_season
"""

import json

import numpy as np
from by_day import CONFIG as SHARED, HERE, Days, fit, log_rate
from fires import features
from fit_dryness import CONFIG as DRY, columns_of, memory
from fit_marks import Sizes
from fit_sizes import CONFIG as SIZES
from scipy import stats
from scipy.optimize import minimize
from score_field import by_hand

from geobench.tutorials.figures import rounded
from geobench.tutorials.settings import read_settings


CONFIG = read_settings(__file__)
ENDS = [SHARED["quantiles"][0], 0.5, SHARED["quantiles"][1]]
MONTHS = np.arange(CONFIG["months"][0], CONFIG["months"][1] + 1)


# ---- a level for each season


def together(numbers, year, month):
    """The covariance of the log of came over expected between months: a slow drift from year to year, what a season shares, and what a month has for itself."""
    drift, span, season, own = np.exp(numbers)
    same = year[:, None] == year
    slow = drift**2 * np.exp(-np.abs(year[:, None] - year) / span)
    return slow + season**2 * same + own**2 * (same & (month[:, None] == month))


def learn(z, year, month):
    """The four numbers of `together`, with a weak prior round where the search starts."""
    start = np.log([CONFIG["level"][k] for k in ("drift", "span", "season", "own")])

    def loss(q):
        away = (q - start) / CONFIG["level"]["loose"]
        return 0.5 * away @ away - stats.multivariate_normal.logpdf(z, cov=together(q, year, month))

    found = minimize(loss, start, method="Nelder-Mead", options=dict(maxiter=CONFIG["steps"]))
    if not found.success:
        raise RuntimeError(f"the search has not ended: {found.message}")
    return found.x


def ahead(numbers, z, year, month, y, rest, rng):
    """Draws of the log of came over expected in the months `rest` of the year `y`, given the months before   [draw month]."""
    n = len(z)
    K = together(numbers, np.append(year, np.full(len(rest), y)), np.append(month, rest))
    A = np.linalg.solve(K[:n, :n], K[:n, n:]).T
    return rng.multivariate_normal(A @ z, K[n:, n:] - A @ K[:n, n:], CONFIG["draws"])


def told(count, came):
    return dict(range=np.quantile(count, ENDS, method="nearest").tolist(), below=float((count < came).mean()))


def score(rows, way):
    low, middle, high = np.array([r[way]["range"] for r in rows]).T
    came = np.array([r["came"] for r in rows])
    return dict(
        factor=float(np.exp(np.abs(np.log(middle / came)).mean())),
        inside=int(((low <= came) & (came <= high)).sum()),
        wide=float(np.exp(np.log(high / low).mean())),
        many=len(rows),
    )


# ---- ten teams


def best(values, many):
    """Which entries of each column are its `many` highest."""
    return np.argsort(np.argsort(-values, 0, kind="stable"), 0, kind="stable") < many


def called(values, past, most, spare, seasons):
    """Teams that stay at home until a box passes a line.

    The line is set so that the earlier seasons would have used up their team days. When a season has used its own, nobody goes out any more.

    Args:
        values: What a box is worth on each day of the season   [box day].
        past: The same for the days of the earlier seasons.
        most: Teams that can be out on one day.
        spare: Team days in a season.
    """
    line = np.sort(np.where(best(past, most), past, -np.inf).ravel())[-int(spare * seasons)]
    out, left = np.zeros(values.shape, bool), spare
    for t in range(values.shape[1]):
        order = np.argsort(-values[:, t], kind="stable")[: int(min(left, most, (values[:, t] > line).sum()))]
        out[order, t] = True
        left -= len(order)
    return out


# ---- hectares


def mean_size(counts, sizes, ahead, rng):
    """Draws of the mean hectares a fire of a season, given its count: a line for the logs through the earlier seasons, with the doubt about the line."""
    X = np.stack([np.ones(len(counts)), np.log(counts)], 1)
    line, *_ = np.linalg.lstsq(X, np.log(sizes), rcond=None)
    free = len(counts) - 2
    var = ((np.log(sizes) - X @ line) ** 2).sum() / free
    x = np.stack([np.ones(len(ahead)), np.log(np.maximum(ahead, 1))], 1)
    wide = np.sqrt(var * (1 + np.einsum("ni,ij,nj->n", x, np.linalg.inv(X.T @ X), x)))
    return np.exp(x @ line + wide * rng.standard_t(free, len(ahead)))


if __name__ == "__main__":
    rng = np.random.default_rng(CONFIG["seed"])
    days = Days()
    fires, year, month = days.fires, days.dates.year.to_numpy(), days.dates.month.to_numpy()
    summer = np.isin(month, MONTHS)
    area = np.zeros(days.counts.shape)
    np.add.at(area, (fires.box, fires.day), fires.area)
    hands = [days.scaled(np.log(memory(days.weather[k], s) + SHARED["tail"])) for k in ("rain", "thirst") for s in DRY["hands"]]
    clock = [1.0, *days.season(SHARED["waves"]), *days.season_by_place()]
    weather = [*columns_of(days), *hands]
    of_size = [*days.season(SHARED["waves"]), *days.today()]
    here = features(days.land.table, days.land)[0][fires.cell]
    at_fires = np.hstack([here, np.stack([np.broadcast_to(c, days.counts.shape)[fires.box, fires.day] for c in of_size], 1)])
    hand = json.loads((HERE / "fits/field.json").read_text())["hand"]  # the running mean of 22.6: days, km and made fires
    m, fire_year = fires.area.to_numpy(), fires.when.dt.year.to_numpy()

    first, last = CONFIG["years"]
    everywhere = {k: np.array([[v[:, (year == y) & (month == n)].sum() for n in MONTHS] for y in range(year[0], last + 1)]) for k, v in dict(came=days.counts, area=area).items()}
    every_year = np.arange(year[0], last + 1)
    rows, teams, levels, shown, first_day = [], {}, {}, {}, {}
    for y in range(first, last + 2):  # the last one is a season that the record doesn't hold
        use, early = year < y, fire_year < y
        offset = np.log(days.share(days.map(use, SHARED["width"])))[:, None]
        rates = {k: np.exp(log_rate(days, c, offset, fit(days, c, offset, use)[0])) for k, c in dict(clock=clock, weather=weather).items()}

        # how many: the months of the season, against the calendar and against its own weather
        past, now = every_year < y, every_year == y
        years_past = np.repeat(every_year[past], len(MONTHS))
        months_past = np.tile(MONTHS, past.sum())
        said = {}
        for name, rate in rates.items():
            expected = np.array([[rate[:, (year == v) & (month == n)].sum() for n in MONTHS] for v in every_year])
            z = np.log((everywhere["came"] + CONFIG["few"]) / (expected + CONFIG["few"]))
            numbers = learn(z[past].ravel(), years_past, months_past)
            said[name] = expected, z, numbers
        expected, z, numbers = said["clock"]
        levels[y] = rounded(np.exp(numbers), 3)
        if y > last:
            usual = expected[-1]  # a year's calendar is the same but for the leap days
            draws = ahead(numbers, z.ravel(), years_past, months_past, y, MONTHS, rng)
            next_one = rng.poisson(usual * np.exp(draws)).sum(1)
            break
        for i, start in enumerate(MONTHS):
            rest, came = MONTHS[i:], int(everywhere["came"][now, i:].sum())
            row = dict(year=y, start=int(start), came=came)
            row["calendar"] = told(rng.poisson(expected[now, i:].sum(), CONFIG["draws"]), came)
            for way, (name, so_far) in dict(level=("clock", 0), season=("clock", i), weather=("weather", i)).items():
                e, zs, q = said[name]
                known_z = np.append(zs[past].ravel(), zs[now][0, :so_far])
                ys, ms = np.append(years_past, np.full(so_far, y)), np.append(months_past, MONTHS[:so_far])
                draws = ahead(q, known_z, ys, ms, y, rest, rng)
                count = rng.poisson(e[now][0, i:] * np.exp(draws)).sum(1)
                row[way] = told(count, came)
                if way == "level" and i == 0:
                    first_day[y] = count
            rows.append(row)

        # where: what each box is worth each morning
        law = Sizes(SIZES["law"], m[early], at_fires[early])
        many = np.bincount(fires.box[early], minlength=len(offset))
        inside = np.stack([np.bincount(fires.box[early], v[early], len(offset)) / np.maximum(many, 1) for v in here.T], 1)
        season = (year <= y) & summer
        columns = np.stack([np.broadcast_to(c, days.counts.shape)[:, season].ravel() for c in of_size], 1)
        Z = np.hstack([np.repeat(inside, season.sum(), 0), columns])
        size = np.concatenate([law.mean(v) for v in np.split(Z, len(offset))]).reshape(len(offset), -1)
        lately = np.exp(by_hand(days, np.log(rates["weather"]), *hand, 1))
        values = dict(
            map=np.repeat(np.exp(offset), season.sum(), 1),
            clock=rates["clock"][:, season],
            fires=rates["weather"][:, season],
            hectares=rates["weather"][:, season] * size,
            lately=lately[:, season] * size,
        )
        its = year[season] == y
        N, A, length = days.counts[:, season][:, its], area[:, season][:, its], int(its.sum())
        for k, v in values.items():
            for K in CONFIG["teams"]:
                outs = {1: best(v[:, its], K)}
                if k != "map":  # a map is worth the same every day, so nobody is called
                    for times in CONFIG["at_once"]:
                        outs[times] = called(v[:, its], v[:, ~its], times * K if times else len(v), K * length, y - year[0])
                for times, out in outs.items():
                    teams.setdefault((k, K, times), []).append([(N * out).sum(), N.sum(), (A * out).sum(), A.sum(), out.sum(), K * length, out.sum(0).max()])
                    if (k, K, y) == ("lately", CONFIG["shown"]["teams"], CONFIG["shown"]["year"]):
                        shown[f"out{times}"] = out
        if y == CONFIG["shown"]["year"]:
            shown |= dict(worth=np.float32(values["lately"][:, its]), usual=best(values["map"][:, its], CONFIG["shown"]["teams"])[:, 0], burned=np.float32(A))
        # a team that knows where the fires will be
        for K in CONFIG["teams"]:
            teams.setdefault(("knows", K, 1), []).append([(N * best(A, K)).sum(), N.sum(), (A * best(A, K)).sum(), A.sum(), K * length, K * length, K])
        print(y, levels[y], rows[-4], flush=True)

    ways = ("calendar", "level", "season", "weather")
    scores = {w: {int(s): score([r for r in rows if r["start"] == s], w) for s in MONTHS} | {"all": score(rows, w)} for w in ways}
    again = rng.integers(last - first + 1, size=(SHARED["redraws"], last - first + 1))
    share = lambda v, a, b: [float(v[:, a].sum() / v[:, b].sum()), *np.quantile(v[again, a].sum(1) / v[again, b].sum(1), SHARED["quantiles"]).tolist()]
    watched = [
        dict(way=k, teams=K, at_once=n, fires=share(v, 0, 1), area=share(v, 2, 3), used=float(v[:, 4].sum() / v[:, 5].sum()), each_used=rounded(v[:, 4] / v[:, 5], 3), out=int(v[:, 6].max()))
        for (k, K, n), v in ((k, np.array(v)) for k, v in teams.items())
    ]

    # how many hectares: the fires of a season times what each of them burns on average
    came, burned = everywhere["came"].sum(1), everywhere["area"].sum(1)
    hectares = []
    for y, count in first_day.items():
        past, truth = every_year < y, float(burned[every_year == y][0])
        hectares.append(dict(year=y, came=truth, level=told(count * mean_size(came[past], (burned / came)[past], count, rng), truth)))
    worst = every_year == CONFIG["worst"]
    above = [*CONFIG["above"], float(burned[worst][0])]
    chance = {}
    for name, some in dict(all=came > 0, without_worst=~worst).items():
        total = next_one * mean_size(came[some], (burned / came)[some], next_one, rng)
        chance[name] = dict(range=np.quantile(total, ENDS).tolist(), above=[float((total > a).mean()) for a in above])
    outside = {int(v): float(area[:, (year == v) & ~summer].sum()) for v in every_year}
    october = {int(v): float(area[:, (year == v) & (month == 10)].sum()) for v in every_year}
    # these rates have seen all years, so their total is right and only the pattern counts
    logs = lambda a, b: np.log(everywhere["came"][:, a:b].sum(1) / said["clock"][0][:, a:b].sum(1))
    alike = lambda a, b: float(np.corrcoef(a, b)[0, 1])
    late = every_year >= first
    facts = dict(
        size_and_count=alike(np.log(came), np.log(burned / came)),
        early_and_late=[alike(logs(0, 2), logs(2, 4)), alike(logs(0, 2)[late], logs(2, 4)[late])],
        weather_and_count=[alike(np.log(came[k]), np.log(said["weather"][0].sum(1)[k])) for k in (came > 0, late)],
        teams=dict(days=int((summer & (year == last)).sum()), boxes=len(days.area)),
    )
    out = dict(
        facts=facts,
        years=every_year.tolist(),
        months=MONTHS.tolist(),
        came=everywhere["came"].astype(int).tolist(),
        calendar=rounded(said["clock"][0], 0),
        weather=rounded(said["weather"][0], 0),
        area=rounded(everywhere["area"], 0),
        level=levels,
        moments=rows,
        score=scores,
        teams=watched,
        hectares=hectares,
        hectares_score=score(hectares, "level"),
        next=dict(count=np.quantile(next_one, ENDS).tolist(), chance=chance, above=above),
        outside=outside,
        october=october,
    )
    print(json.dumps({k: out[k] for k in ("facts", "level", "score", "hectares", "hectares_score", "next", "outside", "october")}, indent=0))
    for w in watched:
        if w["teams"] == CONFIG["shown"]["teams"]:
            print(w["way"], w["at_once"], w["out"], w["each_used"], rounded(w["fires"], 3), rounded(w["area"], 3), round(w["used"], 2))
    (HERE / "fits/season.json").write_text(json.dumps(out, indent=1))
    np.savez_compressed(HERE / "fits/season.npz", **shown)
