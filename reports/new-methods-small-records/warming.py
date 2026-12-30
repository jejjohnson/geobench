"""The warming of the next ten years, by a planet that is one store of heat.

pixi run dvc repro reports/new-methods-small-records/dvc.yaml:warming
"""

from pathlib import Path

import numpy as np
import pandas as pd

from geobench.tutorials.balances import Belief, fit
from geobench.tutorials.benches import as_belief, judge, score, write_bench
from geobench.tutorials.settings import read_settings


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
CONFIG = read_settings(__file__)


def warmed(feedback, capacity, start, forcing):
    """T ← T + (F − λ T) Δt / C, a year at a time: (year, case) in °C."""
    path = [np.broadcast_to(start, np.shape(capacity)).astype(float)]
    for pushed in forcing[:-1]:
        path.append(path[-1] + (pushed - feedback * path[-1]) / capacity)
    return np.stack(path)


def main():
    table = pd.read_csv(HERE / "data/climate.csv")
    table = table[table.year >= CONFIG["begins"]]
    years, warmth, forcing = (
        table[name].to_numpy(float) for name in ("year", "temperature", "forcing")
    )
    # both are counted from the same years, or the box begins out of balance
    first, final = CONFIG["counted_from"]
    forcing = forcing - forcing[(years >= first) & (years <= final)].mean()
    wide, (start, spread) = as_belief(CONFIG["wide"]), CONFIG["start"]
    belief = Belief(np.append(wide.mean, start), np.append(wide.spread, spread))

    # the broken variant never sends any heat back to space
    ways = dict(box=1.0, never_cools=0.0)
    lead, split, truth, says, cases, numbers = [], [], [], {}, [], {}
    for number, last in enumerate(CONFIG["last_seen"], 1):
        seen = years <= last
        asked = (years > last) & (years <= last + CONFIG["ahead"])
        answer = {}
        for way, share in ways.items():

            def path(theta, until, share=share):
                return warmed(
                    share * np.exp(theta[0]), np.exp(theta[1]), theta[2], forcing[until]
                )

            theta = fit(
                lambda theta: path(theta, seen),
                warmth[seen],
                np.full(seen.sum(), CONFIG["noise"]),
                belief,
            )
            answer[way] = path(theta[:, None], seen | asked)[:, 0][asked[seen | asked]]
            numbers |= {
                f"fit.{way}.{last}.feedback": float(share * np.exp(theta[0])),
                f"fit.{way}.{last}.capacity": float(np.exp(theta[1])),
            }
        before = years[seen] > last - CONFIG["line"]
        answer["line"] = np.polyval(
            np.polyfit(years[seen][before] - last, warmth[seen][before], 1),
            years[asked] - last,
        )
        answer["stays"] = np.full(asked.sum(), warmth[seen][-CONFIG["ahead"] :].mean())
        for way, value in answer.items():
            says.setdefault(way, []).append(value)
        lead.append(years[asked] - last)
        split.append(np.full(asked.sum(), number))
        truth.append(warmth[asked])
        shown = (years > last - CONFIG["line"]) & (years <= last + CONFIG["ahead"])
        lines = {
            way: dict(at=years[asked].tolist(), says=value.round(3).tolist())
            for way, value in answer.items()
        }
        cases.append(
            dict(
                name=f"after {last}",
                at=years[shown].tolist(),
                read=warmth[shown].tolist(),
                looks=[dict(seen=CONFIG["line"], lines=lines)],
            )
        )

    lead, split, truth = map(np.concatenate, (lead, split, truth))
    misses = {way: np.concatenate(value) - truth for way, value in says.items()}
    parts = dict(all=lead > 0) | {
        f"year_{k}": lead == k for k in range(1, CONFIG["ahead"] + 1)
    }
    metrics = score(misses, parts, split)
    metrics |= judge(metrics, CONFIG, len(CONFIG["last_seen"])) | numbers
    metrics["year_to_year"] = float(np.abs(np.diff(warmth)).mean())
    late = np.array(CONFIG["last_seen"])[split - 1] >= CONFIG["late_from"]
    metrics |= {
        f"{way}.late.bias": float(miss[late].mean()) for way, miss in misses.items()
    }
    write_bench(ROOT, CONFIG["bench"], metrics, cases)


if __name__ == "__main__":
    main()
