"""The flu wave of a winter as three stocks of people, and the four weeks after today.

pixi run dvc repro reports/two-small-systems/dvc.yaml:epidemic
"""

from pathlib import Path

import numpy as np
from geobench.tutorials.balances import (
    Flow,
    belief_from,
    first_order,
    fit,
    mass_action,
    run,
)
from geobench.tutorials.benches import as_belief, judge, score, write_bench
from geobench.tutorials.settings import read_settings
from geobench.worlds.observers.influenza import read_weekly_cases


ROOT = Path(__file__).resolve().parents[2]
RAW = ROOT / "data" / "raw"
CONFIG = read_settings(__file__)

# people who can fall ill, people who are ill, and people who have been; shares of the pool
WAVE = (
    Flow("well", "ill", mass_action("well", "ill", "contact")),
    Flow("ill", "over", first_order("ill", "recovery")),
)
# the same when nobody ever runs out: new cases come from outside, and only the ill count
EXPONENTIAL = (Flow(None, "ill", first_order("ill", "contact")), *WAVE[1:])


def weekly_cases(flows, theta, weeks):
    """Confirmed cases in 100,000 people in each week, (week, case), from the logarithms of the parameters."""
    growth, pool, first = np.exp(theta)
    recovery = 1 / CONFIG["days_ill"]
    start = dict(well=1 - first, ill=first, over=np.zeros_like(first))
    settings = dict(contact=growth * recovery, recovery=recovery)
    found = run(flows, start, settings, 7.0 * np.arange(weeks + 1), CONFIG["step"])
    # whoever fell ill this week is ill now or over it, and was neither a week ago
    return pool * np.diff(found["ill"] + found["over"], axis=0)


def logs(cases, people):
    """The logarithm of a week's cases, with one case more so that zero has one."""
    return np.log((cases + 1) / people * 1e5)


def fitted(flows, cases, people, belief):
    noise = np.sqrt(CONFIG["noise"] ** 2 + 1 / (cases + 1))
    answer = lambda theta: np.log(weekly_cases(flows, theta, len(cases)) + 1e5 / people)
    return fit(answer, logs(cases, people), noise, belief)


def main():
    states = read_weekly_cases(RAW / CONFIG["record"])
    waves = {}
    longest = max(CONFIG["asked_after"]) + CONFIG["ahead"]
    for year in CONFIG["winters"]:
        for name, state in states.items():
            cases = state.winter(year, *CONFIG["weeks"])
            begun = int(np.argmax(cases / state.people * 1e5 >= CONFIG["begins_at"]))
            waves[year, name] = (cases[begun:], state.people, begun)
            assert len(cases) - begun >= longest, (year, name)

    wide = as_belief(CONFIG["wide"])
    models = dict(balance=WAVE, exponential=EXPONENTIAL)
    whole = {}
    for method, flows in models.items():
        for key, (cases, people, _) in waves.items():
            whole[method, key] = fitted(flows, cases[:longest], people, wide)

    ahead = CONFIG["ahead"]
    misses = {name: [] for name in ("balance", "last", "exponential", "usual")}
    week, split, curves = [], [], []
    for number, year in enumerate(CONFIG["winters"], 1):
        others = [key for key in waves if key[0] != year]
        belief = {m: belief_from([whole[m, key] for key in others]) for m in models}
        # the average of the other winters, week by week since the wave began
        usual = np.mean(
            [logs(waves[key][0][:longest], waves[key][1]) for key in others], axis=0
        )
        for name in states:
            cases, people, begun = waves[year, name]
            truth = logs(cases, people)
            looks = []
            for seen in CONFIG["asked_after"]:
                asked = slice(seen, seen + ahead)
                guess = dict(
                    last=np.full(ahead, truth[seen - 1]),
                    usual=truth[seen - 1] + usual[asked] - usual[seen - 1],
                )
                for method, flows in models.items():
                    theta = fitted(flows, cases[:seen], people, belief[method])
                    line = weekly_cases(flows, theta[:, None], seen + ahead)[:, 0]
                    guess[method] = np.log(line[asked] + 1e5 / people)
                for method, value in guess.items():
                    misses[method].append(value - truth[asked])
                # each line starts at the last week that was seen
                at = np.arange(seen, seen + ahead + 1).tolist()
                lines = {
                    m: dict(
                        at=at,
                        says=(np.exp(np.r_[truth[seen - 1], v]) - 1e5 / people)
                        .round(2)
                        .tolist(),
                    )
                    for m, v in guess.items()
                }
                looks.append(dict(seen=seen, lines=lines))
                week.append(np.arange(1, ahead + 1))
                split.append(np.full(ahead, number))
            shown = cases[:longest] / people * 1e5
            curves.append(
                dict(
                    name=f"{name}, winter of {year}",
                    at=np.arange(1, longest + 1).tolist(),
                    read=shown.round(2).tolist(),
                    looks=looks,
                )
            )

    misses = {name: np.concatenate(value) for name, value in misses.items()}
    week, split = np.concatenate(week), np.concatenate(split)
    parts = dict(all=week > 0) | {f"week_{k}": week == k for k in range(1, ahead + 1)}
    metrics = score(misses, parts, split)
    metrics |= judge(metrics, CONFIG, len(CONFIG["winters"]))
    fits = np.exp([whole["balance", key] for key in waves])
    metrics |= {
        f"fit.{name}": float(value)
        for name, value in zip(CONFIG["wide"], np.median(fits, axis=0), strict=True)
    }
    metrics |= dict(waves=float(len(waves)), forecasts=float(len(split) // ahead))
    write_bench(ROOT, CONFIG["bench"], metrics, curves)


if __name__ == "__main__":
    main()
