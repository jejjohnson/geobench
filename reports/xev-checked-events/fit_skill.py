"""Tutorial 18.4: four forecasters of wet days in València, scored day by day, spell by spell, by the first day of a spell, and by what a user saves. Writes `fits/skill.json`.

pixi run dvc repro reports/xev-checked-events/dvc.yaml:fit_skill
"""

import json

import numpy as np
from diagnostix.skill import (
    accuracy,
    contingency_table,
    critical_success_index,
    equitable_threat_score,
    probability_of_detection,
    success_ratio,
)
from rain import CONFIG as RAIN
from skill import (
    CONFIG as RULES,
    HERE,
    by_start,
    chances,
    matched,
    measured,
    record,
    shifted,
    spells,
    threshold,
    value,
)

from geobench.tutorials.settings import read_settings


CONFIG = read_settings(__file__)
OTHERS = range(CONFIG["others"][0], CONFIG["others"][1] + 1)


def told(table):
    """The counts of a table, and the scores that are made from them."""
    return dict(
        counts=[
            int(table.hits),
            int(table.false_alarms),
            int(table.misses),
            int(table.correct_negatives),
        ],
        hit=float(probability_of_detection(table)),
        right=float(success_ratio(table)),
        csi=float(critical_success_index(table)),
        ets=float(equitable_threat_score(table)),
        accuracy=float(accuracy(table)),
    )


def by_spell(warned, wet, there, late):
    """The warnings and spells that match, and how many spells the same warnings hit in other years. A day without a measurement ends a spell but not a warning."""
    warnings, came, pairs = matched(measured(warned, there), wet, late)
    chance = [
        matched(measured(w, there), wet, late)[2] for w in shifted(warned, OTHERS)
    ]
    return dict(
        warnings=warnings,
        spells=came,
        pairs=pairs,
        hit=pairs / came,
        right=pairs / max(warnings, 1),
        by_chance=float(np.mean(chance)) / came,
    )


def by_day(warned, wet, there):
    """The table of the days with a measurement."""
    return contingency_table(warned, wet, valid=there)


def curve(chance, wet, there):
    """Hits, false alarms and the critical success index for a row of thresholds, day by day and by first days."""
    cuts = np.quantile(chance, np.linspace(0, 1, CONFIG["curve"] + 1)[:-1])
    # more of them where the chances are high
    cuts = np.unique(
        np.concatenate(
            [cuts, np.quantile(chance, 1 - np.geomspace(0.002, 0.2, CONFIG["curve"]))]
        )
    )
    rows = []
    for cut in cuts:
        warned = chance > cut
        day, first = by_day(warned, wet, there), by_start(warned, wet, there)
        rows.append(
            [
                float(cut),
                float(warned.mean()),
                *(
                    float(f(t))
                    for t in (day, first)
                    for f in (
                        probability_of_detection,
                        success_ratio,
                        critical_success_index,
                    )
                ),
            ]
        )
    return rows


def again(warned, wet, there, years, rng, table=by_day):
    """The scores of records that are made of whole years drawn again: an array for each forecaster, a row for each record. All forecasters get the same years."""
    names = np.unique(years)
    picks = rng.integers(len(names), size=(CONFIG["copies"], len(names)))
    out = {}
    for name, w in warned.items():
        tables = np.array(
            [
                _cells(table(w[years == y], wet[years == y], there[years == y]))
                for y in names
            ]
        )
        hits, false, misses = np.moveaxis(tables[picks].sum(1), -1, 0)
        out[name] = np.stack(
            [
                hits / (hits + misses),
                hits / (hits + false),
                hits / (hits + false + misses),
            ],
            -1,
        )
    return out


def _cells(t):
    return float(t.hits), float(t.false_alarms), float(t.misses)


def worth(chance, wet):
    """What a user gets who protects when the chance is above cost over loss, for each ratio; and with one fixed warning for all users."""
    ratios = np.geomspace(*CONFIG["ratios"])
    base = wet.mean()
    rate = lambda w: (w[wet].mean(), w[~wet].mean())
    own = [value(*rate(chance > r), base, r) for r in ratios]
    return ratios, own


def fixed_worth(warned, wet):
    base = wet.mean()
    hit, false = warned[wet].mean(), warned[~wet].mean()
    return value(hit, false, base, np.geomspace(*CONFIG["ratios"])).tolist()


def range_of(values):
    return np.quantile(values, [0.5, 0.05, 0.95], axis=0).tolist()


if __name__ == "__main__":
    rain, days = record()
    learn = np.asarray(days.year < RULES["learn_until"])
    chance, gain = chances(rain, days, learn)
    # the later years stay on the calendar, but days without a measurement can't be scored
    early, late = np.isfinite(rain) & learn, ~learn
    there = np.isfinite(rain[late])
    wet = np.nan_to_num(rain[late]) >= RAIN["wet"]
    years = days.year.to_numpy()[late]
    count = len(np.unique(days.year[learn]))
    warned = {
        n: {k: p[late] > threshold(p[early], n * count) for k, p in chance.items()}
        for n in CONFIG["warned"]
    }
    usual = warned[CONFIG["usual"]]
    # the same for a user who only asks when a spell starts: no warning on the day after a wet day, and as many as before on the other days
    fresh = ~np.concatenate([[False], np.nan_to_num(rain[:-1]) >= RAIN["wet"]])
    ready = {
        k: (p[late] > threshold(p[early & fresh], CONFIG["usual"] * count))
        & fresh[late]
        for k, p in chance.items()
    }
    rng = np.random.default_rng(CONFIG["seed"])
    drawn = again(usual, wet, there, years, rng)
    drawn_ready = again(ready, wet, there, years, rng, by_start)
    # chances high enough for a user whose cost is this share of the loss
    high = {k: (p[late] > CONFIG["high"])[there] for k, p in chance.items()}
    first, last = spells(wet)
    length = last - first + 1
    out = dict(
        days=int(there.sum()),
        wet=int(wet.sum()),
        spells=len(first),
        lengths=np.bincount(length).tolist(),
        gain=gain,
        cuts={
            str(n): {
                k: float(threshold(p[early], n * count)) for k, p in chance.items()
            }
            for n in CONFIG["warned"]
        },
        never=float((~wet[there]).mean()),
        day={
            str(n): {k: told(by_day(w, wet, there)) for k, w in v.items()}
            for n, v in warned.items()
        },
        start={
            str(n): {k: told(by_start(w, wet, there)) for k, w in v.items()}
            for n, v in warned.items()
        },
        ready={k: told(by_start(w, wet, there)) for k, w in ready.items()},
        ready_error={k: range_of(v) for k, v in drawn_ready.items()},
        # the hit rate over that of the rain before
        ready_better={
            k: range_of(v[:, 0] - drawn_ready["rain"][:, 0])
            for k, v in drawn_ready.items()
        },
        spell={
            str(d): {k: by_spell(w, wet, there, d) for k, w in usual.items()}
            for d in CONFIG["late"]
        },
        error={k: range_of(v) for k, v in drawn.items()},
        # the critical success index over that of the rain before
        better={k: range_of(v[:, 2] - drawn["rain"][:, 2]) for k, v in drawn.items()},
        curve={k: curve(p[late], wet, there) for k, p in chance.items()},
        ratios=np.geomspace(*CONFIG["ratios"]).tolist(),
        worth={k: worth(p[late][there], wet[there])[1] for k, p in chance.items()},
        fixed={k: fixed_worth(w[there], wet[there]) for k, w in usual.items()},
        high={
            k: dict(days=int(h.sum()), wet=int((h & wet[there]).sum()))
            for k, h in high.items()
        },
        highest={k: float(p[late][there].max()) for k, p in chance.items()},
        heavier={},
        windows={},
    )
    for heavy in CONFIG["heavier"]:
        came = np.nan_to_num(rain[late]) >= heavy
        out["heavier"][str(heavy)] = dict(
            days=int(came.sum()),
            **{k: told(by_day(w, came, there)) for k, w in usual.items()},
        )
    # warnings without any skill: every so many days, one that is so long
    for long in CONFIG["windows"]:
        gap = round(long * 365.25 / CONFIG["usual"])
        blind = np.arange(len(wet)) % gap < long
        out["windows"][str(long)] = dict(
            share=float(blind[there].mean()),
            spell=by_spell(blind, wet, there, 0),
            day=told(by_day(blind, wet, there)),
        )
    (HERE / "fits/skill.json").write_text(json.dumps(out, indent=1))
    show = lambda d: {
        k: round(v, 3) if isinstance(v, float) else v for k, v in d.items()
    }
    print(
        {
            k: out[k]
            for k in ("days", "wet", "spells", "lengths", "gain", "never", "cuts")
        }
    )
    for part in ("day", "start", "spell", "heavier", "windows"):
        for n, v in out[part].items():
            for k, d in v.items():
                print(part, n, k, show(d) if isinstance(d, dict) else d)
    print("high", out["high"], out["highest"], "ready better", out["ready_better"])
    print("ready", {k: show(v) for k, v in out["ready"].items()}, out["ready_error"])
    print("error", out["error"], "better", out["better"])
    for k, rows in out["curve"].items():
        best = max(rows, key=lambda r: r[4])
        print(k, "best csi", [round(v, 3) for v in best])
    for k, v in out["worth"].items():
        i = [
            int(np.argmin(np.abs(np.array(out["ratios"]) - r)))
            for r in (0.02, 0.05, 0.1, 0.2, 0.4, 0.6)
        ]
        print(k, [round(v[j], 2) for j in i], [round(out["fixed"][k][j], 2) for j in i])
