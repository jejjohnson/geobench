"""Tutorial 22.2: does the weather of the day say how large a fire gets? Writes `fits/sizes.json`.

pixi run dvc repro reports/xev-fires-by-day/dvc.yaml:fit_sizes
"""

import json

import numpy as np
from by_day import CONFIG as SHARED, HERE, Days, Gain, fit, grouped, log_rate
from fires import features, ranged
from fit_covariates import with_level
from fit_marks import CONFIG as OLD, LINE, Sizes, fit_large

from geobench.tutorials.figures import rounded
from geobench.tutorials.settings import read_settings


CONFIG = read_settings(__file__)
ENDS = SHARED["quantiles"]


def bernoulli(passed, p):
    """The log score of a chance."""
    return np.where(passed, np.log(p), np.log1p(-p))


def soon_and_near(fires):
    """Pairs of fires that began within some days of each other, and how far apart they were   [km]. The days and distances are those of 21.4."""
    when = fires.when.to_numpy().astype("datetime64[m]").astype(float) / (24 * 60)
    order = np.argsort(when, kind="stable")
    when, where = when[order], fires[["x", "y"]].to_numpy()[order]
    later = np.searchsorted(when, when + OLD["days"]) - np.arange(len(when)) - 1
    i = np.repeat(np.arange(len(when)), later)
    j = i + 1 + np.arange(len(i)) - np.repeat(np.cumsum(later) - later, later)
    away = np.hypot(*(where[i] - where[j]).T)
    near = away < OLD["near"][-1]
    return order[i[near]], order[j[near]], np.searchsorted(OLD["near"], away[near], side="right") - 1


def alike(left, year, pairs, rng):
    """The correlation of what is left of the sizes between neighbours, by distance, and what chance gives when the fires of a year swap their sizes."""
    i, j, k = pairs
    group = lambda v: np.bincount(year - year.min(), v) / np.bincount(year - year.min())
    left = left - group(left)[year - year.min()]
    left = left / np.sqrt(group(left**2))[year - year.min()]
    many = np.bincount(k, minlength=len(OLD["near"]) - 1)
    seen = lambda z: np.bincount(k, z[i] * z[j], len(many)) / many
    rows = [np.flatnonzero(year == y) for y in np.unique(year)]

    def swapped():
        z = left.copy()
        for r in rows:
            z[r] = rng.permutation(z[r])
        return z

    chance = np.quantile([seen(swapped()) for _ in range(CONFIG["shuffles"])], ENDS, axis=0)
    return dict(edges=OLD["near"], seen=rounded(seen(left), 4), chance=rounded(chance, 4), pairs=many.tolist())


if __name__ == "__main__":
    rng = np.random.default_rng(CONFIG["seed"])
    days = Days()
    gain, fires, day, box = Gain(days), days.fires, days.fires.day.to_numpy(), days.fires.box.to_numpy()
    m, year = fires.area.to_numpy(), fires.when.dt.year.to_numpy()
    learn = days.known[day]

    # what is known of a fire when it starts: the land there, the time of the year, the weather of the day, the hour
    at = lambda columns: np.stack([np.broadcast_to(c, days.counts.shape)[box, day] for c in columns], 1)
    here = features(days.land.table, days.land)[0][fires.cell]
    season, today = at(days.season(SHARED["waves"])), at(days.today())
    clock = 2 * np.pi * (fires.when.dt.hour + fires.when.dt.minute / 60).to_numpy()[:, None] / 24
    hour = np.hstack([f(k * clock) for k in CONFIG["hour_waves"] for f in (np.sin, np.cos)])
    sets = {
        "none": here[:, :0],
        "place": here,
        "season": np.hstack([here, season]),
        "weather": np.hstack([here, season, today]),
        "hour": np.hstack([here, season, today, hour]),
    }

    # the chance to pass a size, and the law above 10 ha; the hidden years are drawn again in pieces of four weeks
    place = np.cumsum(gain.hidden)[day[~learn]] - 1
    pieces = gain.piece[place]
    over = lambda v: gain.ranged(np.bincount(pieces, v, len(gain.many)))
    passing, chances = {}, {}
    for a in CONFIG["above"]:
        big = m > a
        chances[a] = {}
        for name, Z in sets.items():
            X = with_level(Z)
            beta = fit_large(big[learn], X[learn], np.ones(learn.sum()))[0]
            chances[a][name] = 1 / (1 + np.exp(-X[~learn] @ beta))
        score = {k: bernoulli(big[~learn], p) for k, p in chances[a].items()}
        n = int(CONFIG["top"] * (~learn).sum())
        passing[a] = dict(
            came=int(big[~learn].sum()),
            expected={k: float(p.sum()) for k, p in chances[a].items()},
            gain={k: over(v - score["none"]) for k, v in score.items()},
            more={b: over(score[b] - score[k]) for k, b in zip(sets, list(sets)[1:], strict=False)},
            top={k: float(big[~learn][np.argsort(-p, kind="stable")[:n]].sum() / big[~learn].sum()) for k, p in chances[a].items()},
        )
        print(a, passing[a])

    laws = {k: Sizes(CONFIG["law"], m[learn], Z[learn]) for k, Z in sets.items()}
    parts = {k: laws[k].log_score(m[~learn], Z[~learn]) for k, Z in sets.items()}
    law = {k: dict(chance=over(a - parts["none"][0]), size=over(b - parts["none"][1])) for k, (a, b) in parts.items()}
    print(law)

    # the fires in groups along the weather: how many pass each size
    thirst, wind = days.weather["thirst"][box, day], days.weather["wind"][box, day]
    ways = {}
    for name, v in dict(thirst=thirst, wind=wind, hour=fires.when.dt.hour.to_numpy().astype(float)).items():
        group = grouped(v, CONFIG["groups"])
        if name == "hour":
            group = v.astype(int)
        many = np.bincount(group)
        ways[name] = dict(
            at=rounded(np.bincount(group, v) / many, 2),
            many=many.tolist(),
            **{f"over{a}": rounded(np.bincount(group, m > a) / many, 5) for a in CONFIG["above"]},
        )

    # where and when hectares burn: watch some boxes on some days, picked by the fires or by the hectares that are expected
    one, known, hidden = 1.0, days.known, gain.hidden
    offset = np.log(days.share(days.map(known, SHARED["width"])))[:, None]
    columns = [one, *days.season(SHARED["waves"]), *days.season_by_place(), *days.today()]
    rate = np.exp(log_rate(days, columns, offset, fit(days, columns, offset)[0]))[:, hidden]
    # the land of a box: the mean over the places of its known fires
    inside = np.stack([np.bincount(box[learn], z[learn]) / np.bincount(box[learn]) for z in here.T], 1)
    many_days = int(hidden.sum())
    full = lambda c: np.broadcast_to(c, days.counts.shape)[:, hidden].ravel()
    Z = np.hstack([np.repeat(inside, many_days, 0), np.stack([full(c) for c in [*days.season(SHARED["waves"]), *days.today()]], 1)])
    size = np.concatenate([laws["weather"].mean(z) for z in np.split(Z, len(rate))]).reshape(rate.shape)
    burned = np.zeros(days.counts.shape)
    np.add.at(burned, (box, day), m)
    burned, came = burned[:, hidden], days.counts[:, hidden]
    always = np.repeat(np.exp(offset), many_days, 1)
    n = int(CONFIG["guard"] * rate.size)
    guard = {}
    for k, v in {"map": always, "fires": rate, "hectares": rate * size}.items():
        best = np.argsort(-v.ravel(), kind="stable")[:n]
        kept = np.zeros(rate.size, bool)
        kept[best] = True
        kept = kept.reshape(rate.shape)
        guard[k] = dict(
            fires=gain.ranged(np.bincount(gain.piece, (kept * came).sum(0))),
            area=ranged(np.bincount(gain.piece, (kept * burned).sum(0)), np.bincount(gain.piece, burned.sum(0)), gain.again, ENDS),
            days=int(kept.any(0).sum()),
            north=float(kept[days.places[:, 0] >= CONFIG["north"]].sum() / kept.sum()),
            thirst=float(np.median(days.weather["thirst"][:, hidden][kept])),
            years={int(y): float((kept * burned)[:, days.dates.year[hidden] == y].sum() / burned[:, days.dates.year[hidden] == y].sum()) for y in np.unique(days.dates.year[hidden])},
        )
    print(guard)


    # a year's hectares, when we are told its fires, their places and days: the law comes from the other years
    sums = {}
    for y in np.unique(year):
        its = year == y
        sums[int(y)] = dict(fires=int(its.sum()), came=float(m[its].sum())) | {
            k: rounded(np.quantile(Sizes(CONFIG["law"], m[~its], sets[k][~its]).draw(sets[k][its], rng, CONFIG["draws"]).sum(1), [ENDS[0], 0.5, ENDS[1]]), 0)
            for k in ("none", "place", "weather")
        }
        print(y, sums[int(y)], flush=True)
    inside_range = {k: sum(v[k][0] <= v["came"] <= v[k][2] for v in sums.values()) for k in ("none", "place", "weather")}
    print(inside_range)

    # do neighbours stay alike in size? the logarithms, less what the law expects
    pairs, kin = soon_and_near(fires), {}
    for k in ("none", "place", "weather", "season"):
        X = with_level(sets[k])
        left = np.log(m) - X @ np.linalg.lstsq(X[learn], np.log(m[learn]), rcond=None)[0]
        kin[k] = alike(left, year, pairs, rng)
        print(k, kin[k], flush=True)

    # the days with the most hectares
    by_day = np.bincount(day, m, len(days.dates))
    worst = np.sort(by_day)[::-1]
    # two days of one summer, against every other pair of days in that month
    first = days.dates.get_loc(CONFIG["story"])
    pair = days.counts.sum(0)[:-1] + days.counts.sum(0)[1:]
    same = (days.dates.month == days.dates[first].month)[:-1] & (days.dates.month == days.dates[first].month)[1:]
    story = dict(fires=int(pair[first]), area=float(by_day[first : first + 2].sum()), pairs=int(same.sum()), as_many=int((pair[same] >= pair[first]).sum()), usual=float(np.median(pair[same])))
    hidden_area, largest = np.sort(m[~learn])[::-1], m > CONFIG["above"][-1]
    facts = dict(
        story=story,
        wind_and_thirst=float(np.corrcoef(wind, thirst)[0, 1]),
        half_hidden=int((np.cumsum(hidden_area) < hidden_area.sum() / 2).sum()) + 1,
        largest=int(largest[~learn].sum()),
        largest_early=int((largest & ~learn & (fires.when.dt.hour < CONFIG["afternoon"]).to_numpy()).sum()),
    )
    print(facts)
    out = dict(
        facts=facts,
        fires=len(m),
        hidden=int((~learn).sum()),
        line=LINE,
        area=float(m.sum()),
        passing=passing,
        law=law,
        numbers={k: rounded(v.numbers, 4) for k, v in laws.items()},
        ways=ways,
        guard=guard,
        sums=sums,
        inside=inside_range,
        alike=kin,
        half_days=int((np.cumsum(worst) < m.sum() / 2).sum()) + 1,
        worst=[[str(days.dates[i].date()), float(by_day[i]), int(days.counts[:, i].sum())] for i in np.argsort(-by_day)[: CONFIG["worst"]]],
    )
    (HERE / "fits/sizes.json").write_text(json.dumps(out, indent=1))
