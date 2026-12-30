"""Tutorial 18.2: how many hurricanes are still to come, and when the next one comes. Each season from 1991 on is forecast from the ones before it. Writes `fits/coming.json`.

pixi run dvc repro reports/xev-checked-events/dvc.yaml:fit_coming
"""

import json

import numpy as np
from coming import (
    CONFIG as RULES,
    FIRST,
    HERE,
    LAST,
    believed,
    day_of,
    hurricanes,
    quiet,
    range_of,
    share,
    to_come,
    totals,
)
from scipy import stats

from geobench.tutorials.settings import read_settings


CONFIG = read_settings(__file__)
YEAR = 365.0


def laws(counts):
    """What four forecasters believe after some seasons: the best rate as if it were known, the rate with its error, seasons that differ, and the same from the last seasons only."""
    recent = counts[-CONFIG["recent"] :]
    return dict(
        known=None,
        rate=believed(counts, vary=False),
        seasons=believed(counts),
        recent=believed(recent),
    )


def forecast(name, belief, mean, so_far, done, left):
    if name == "known":
        return stats.poisson.pmf(np.arange(RULES["most"] + 1), mean * left)
    return to_come(belief, so_far, done, left)


def counts_to_come(table):
    """For each date and forecaster: the score, the 90 % ranges and where the truth was in its law."""
    names, out, rows = ("known", "rate", "seasons", "recent"), {}, {}
    counts = totals(table)
    for date in CONFIG["dates"]:
        day, told = day_of(date), {k: [] for k in names}
        for season in range(CONFIG["from"], LAST + 1):
            past = table[table.season < season]
            before, now = counts[: season - FIRST], table[table.season == season]
            so_far = int((now.day < day).sum())
            came = len(now) - so_far
            done = float(share(past.day.to_numpy(), day))
            for name, belief in laws(before).items():
                law = forecast(name, belief, before.mean(), so_far, done, 1 - done)
                low, high = range_of(law)[1:]
                told[name].append(
                    dict(
                        score=float(np.log(law[came])),
                        inside=bool(low <= came <= high),
                        width=high - low,
                        rank=float(law[:came].sum() + 0.5 * law[came]),
                    )
                )
            rows.setdefault(date, []).append([season, so_far, came])
        out[date] = {
            k: dict(
                gain=sum(
                    r["score"] - q["score"]
                    for r, q in zip(v, told["known"], strict=True)
                ),
                inside=float(np.mean([r["inside"] for r in v])),
                width=float(np.mean([r["width"] for r in v])),
                ranks=[r["rank"] for r in v],
            )
            for k, v in told.items()
        }
    return out, rows


def soon(table):
    """The chance of a hurricane in the next days, at each date of each season, with the season's shape and with a constant rate."""
    counts, rows = totals(table), []
    for season in range(CONFIG["from"], LAST + 1):
        past = table.day[table.season < season].to_numpy()
        before, now = counts[: season - FIRST], table[table.season == season].day
        belief = believed(before)
        for date in CONFIG["asked"]:
            day = day_of(date)
            so_far, done = int((now < day).sum()), float(share(past, day))
            for ahead in CONFIG["ahead"]:
                came = bool(((now >= day) & (now < day + ahead)).any())
                left = float(share(past, day + ahead)) - done
                told = dict(
                    season=1 - quiet(belief, so_far, done, left),
                    constant=float(-np.expm1(-before.mean() * ahead / YEAR)),
                )
                rows.append(dict(date=date, ahead=ahead, came=came, **told))
    return rows


def judged(rows):
    """How often a hurricane came where each forecaster said about the same, and the score."""
    out = {}
    for ahead in CONFIG["ahead"]:
        some = [r for r in rows if r["ahead"] == ahead]
        came = np.array([r["came"] for r in some])
        out[str(ahead)] = dict(asked=len(some), came=int(came.sum()))
        for name in ("season", "constant"):
            p = np.array([r[name] for r in some])
            place = np.digitize(p, CONFIG["groups"][1:-1])
            out[str(ahead)][name] = dict(
                score=float(np.log(np.where(came, p, 1 - p)).sum()),
                groups=[
                    [
                        int((place == g).sum()),
                        float(p[place == g].mean()),
                        float(came[place == g].mean()),
                    ]
                    for g in np.unique(place)
                ],
            )
    return out


def decades(table):
    """The count of ten seasons, forecast from the ones before, with a rate that never changes."""
    counts, long, out = totals(table), CONFIG["decade"], []
    for start in range(CONFIG["from"], LAST - long + 2):
        before = counts[: start - FIRST]
        came = int(counts[start - FIRST :][:long].sum())
        row = dict(start=start, came=came)
        rng = np.random.default_rng([CONFIG["seed"], start])
        for name, belief in laws(before).items():
            if name == "known":
                drawn = rng.poisson(before.mean() * long, CONFIG["draws"])
            else:
                drawn = ahead_of(belief, long, rng)
            row[name] = np.quantile(drawn, [0.5, 0.05, 0.95]).tolist()
        out.append(row)
    return out


def ahead_of(belief, seasons, rng):
    """Draws of the count of some whole seasons to come."""
    i = rng.choice(len(belief.weight), CONFIG["draws"], p=belief.weight)
    size = (seasons, len(i))
    active = rng.gamma(belief.alike[i], 1 / belief.alike[i], size)
    return rng.poisson(belief.level[i] * active).sum(0)


def parts(counts):
    """Where the variance of the next season's count, and of the next ten, comes from: chance, seasons that differ, and a rate that isn't known."""
    b = believed(counts)
    mean = float(b.weight @ b.level)
    differ = float(b.weight @ (b.level**2 / b.alike))
    unknown = float(b.weight @ b.level**2) - mean**2
    return {
        str(n): dict(
            mean=n * mean, chance=n * mean, seasons=n * differ, rate=n**2 * unknown
        )
        for n in (1, CONFIG["decade"])
    }


def wait(table):
    """The wait for the next hurricane from some dates, after the whole record: its quantiles in days, the chance that there's none left this year, and the waits that came."""
    counts, days, out = totals(table), table.day.to_numpy(), {}
    belief, usual = believed(counts), {}
    ahead = np.arange(0, 2 * 365 + 1.0)
    when = np.sort((table.season - FIRST) * YEAR + table.day.clip(upper=YEAR - 0.01))
    for date in CONFIG["asked"]:
        day = day_of(date)
        done = float(share(days, day))
        so_far = round(counts.mean() * done)
        rest = quiet(belief, so_far, done, 1 - done)
        this = np.array(
            [
                quiet(
                    belief, so_far, done, max(float(share(days, day + a)) - done, 0.0)
                )
                if day + a <= YEAR
                else rest
                for a in ahead
            ]
        )
        then = np.array(
            [
                quiet(belief, 0, 0.0, float(share(days, day + a - YEAR)))
                if day + a > YEAR
                else 1.0
                for a in ahead
            ]
        )
        left = this * then
        starts = np.arange(len(counts)) * YEAR + day
        place = np.searchsorted(when, starts)
        real = when[place[place < len(when)]] - starts[place < len(when)]
        out[date] = dict(
            days=[int(np.argmax(left <= q)) for q in (0.95, 0.5, 0.05)],
            mean=float(left.sum() - 0.5),
            none_left=float(rest),
            left=left.tolist(),
            came=np.quantile(real, [0.05, 0.5, 0.95]).tolist(),
        )
        usual[date] = real.tolist()
    return out, usual


if __name__ == "__main__":
    table = hurricanes()
    counts = totals(table)
    score, rows = counts_to_come(table)
    asked = soon(table)
    waits, came = wait(table)
    belief = believed(counts)
    alike = belief.alike
    order = np.argsort(alike)
    ends = np.searchsorted(np.cumsum(belief.weight[order]), [0.5, 0.05, 0.95])
    out = dict(
        hurricanes=len(table),
        counts=counts.tolist(),
        spread=float(counts.var(ddof=1) / counts.mean()),
        # how much the seasons differ: one standard deviation of the activity
        differ=(alike[order][ends] ** -0.5).tolist(),
        score=score,
        rows=rows,
        correlation={
            d: float(
                np.corrcoef(
                    np.array(
                        [
                            [
                                int((g.day < day_of(d)).sum()),
                                int((g.day >= day_of(d)).sum()),
                            ]
                            for _, g in table.groupby("season")
                        ]
                    ).T
                )[0, 1]
            )
            for d in CONFIG["dates"]
        },
        soon=judged(asked),
        by_date={
            d: {
                str(a): [
                    float(
                        np.mean(
                            [
                                r["season"]
                                for r in asked
                                if (r["date"], r["ahead"]) == (d, a)
                            ]
                        )
                    ),
                    float(
                        np.mean(
                            [
                                r["came"]
                                for r in asked
                                if (r["date"], r["ahead"]) == (d, a)
                            ]
                        )
                    ),
                ]
                for a in CONFIG["ahead"]
            }
            for d in CONFIG["asked"]
        },
        decades=decades(table),
        parts=parts(counts),
        wait=waits,
        waits_that_came=came,
    )
    (HERE / "fits/coming.json").write_text(json.dumps(out, indent=1))
    for k, v in out["score"].items():
        print(
            k,
            {
                n: [round(s["gain"], 2), round(s["inside"], 2), round(s["width"], 1)]
                for n, s in v.items()
            },
        )
    print(
        {
            k: v
            for k, v in out.items()
            if k in ("spread", "differ", "correlation", "soon", "by_date", "parts")
        }
    )
    print({k: {n: q for n, q in v.items() if n != "left"} for k, v in waits.items()})
    for d in out["decades"]:
        print(d)
