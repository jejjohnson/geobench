"""A drug as two stocks, in the gut and in the blood, and the blood samples still to come.

pixi run dvc repro reports/two-small-systems/dvc.yaml:drug
"""

from pathlib import Path

import numpy as np
from geobench.tutorials.balances import Flow, belief_from, first_order, fit, run
from geobench.tutorials.benches import as_belief, judge, score, write_bench
from geobench.tutorials.settings import read_settings
from geobench.worlds.observers.theophylline import read_blood_levels


ROOT = Path(__file__).resolve().parents[2]
RAW = ROOT / "data" / "raw"
CONFIG = read_settings(__file__)

# what was swallowed and is still in the gut, and what is in the blood; mg per kg of the person
DOSE = (
    Flow("gut", "blood", first_order("gut", "absorption")),
    Flow("blood", None, first_order("blood", "loss")),
)


def levels(theta, dose, hours, at_once=False):
    """The drug in the blood, (sample, case) in mg/L, from the logarithms of the parameters."""
    absorption, loss, volume = np.exp(theta)
    swallowed, nothing = np.full_like(volume, dose), np.zeros_like(volume)
    start = (
        dict(gut=nothing, blood=swallowed)
        if at_once
        else dict(gut=swallowed, blood=nothing)
    )
    found = run(
        DOSE,
        start,
        dict(absorption=absorption, loss=loss),
        np.r_[0.0, hours],
        CONFIG["step"],
    )
    return found["blood"][1:] / volume


def fitted(person, seen, belief, at_once=False):
    answer = lambda theta: levels(theta, person.dose, person.hours[seen], at_once)
    return fit(
        answer, person.levels[seen], np.full(seen.sum(), CONFIG["noise"]), belief
    )


def main():
    people = read_blood_levels(RAW / CONFIG["record"])
    wide = as_belief(CONFIG["wide"])
    ways = dict(balance=False, no_gut=True)
    everything = lambda person: np.ones(len(person.hours), bool)
    whole = {
        way: [fitted(p, everything(p), wide, at_once) for p in people]
        for way, at_once in ways.items()
    }

    misses = {
        name: [] for name in ("balance", "average", "scaled", "dose_only", "no_gut")
    }
    hour, split, curves = [], [], []
    for number, person in enumerate(people, 1):
        others = [k for k, other in enumerate(people) if other is not person]
        seen = person.hours <= CONFIG["seen_until"]

        def average(hours, person=person, others=others):
            # the other people's levels, joined by lines, for this person's dose
            shares = [
                np.interp(hours, people[k].hours, people[k].levels) / people[k].dose
                for k in others
            ]
            return person.dose * np.mean(shares, axis=0)

        fine = np.linspace(0, person.hours[-1], 121)
        at = {"asked": person.hours[~seen], "fine": fine}
        before = average(person.hours[seen])
        times = person.levels[seen] @ before / (before @ before)
        guess = {
            name: dict(average=average(hours), scaled=times * average(hours))
            for name, hours in at.items()
        }
        for way, at_once in ways.items():
            belief = belief_from([whole[way][k] for k in others])
            theta = fitted(person, seen, belief, at_once)
            for name, hours in at.items():
                guess[name][way] = levels(theta[:, None], person.dose, hours, at_once)[
                    :, 0
                ]
                if way == "balance":
                    guess[name]["dose_only"] = levels(
                        belief.mean[:, None], person.dose, hours
                    )[:, 0]
        for method, value in guess["asked"].items():
            misses[method].append(value - person.levels[~seen])
        hour.append(person.hours[~seen])
        split.append(np.full((~seen).sum(), number))
        lines = {
            method: dict(at=fine.round(3).tolist(), says=value.round(3).tolist())
            for method, value in guess["fine"].items()
        }
        curves.append(
            dict(
                name=f"Person {person.person}",
                at=person.hours.tolist(),
                read=person.levels.tolist(),
                looks=[dict(seen=int(seen.sum()), lines=lines)],
            )
        )

    misses = {name: np.concatenate(value) for name, value in misses.items()}
    hour, split = np.concatenate(hour), np.concatenate(split)
    # the hour that each blood sample was planned for: the nearest in the list
    planned = np.array(CONFIG["planned"])
    nearest = planned[np.abs(hour[:, None] - planned).argmin(axis=1)]
    late = nearest >= CONFIG["later_from"]
    parts = dict(all=hour > 0, first=~late, late=late)
    parts |= {f"hour_{k:g}": nearest == k for k in planned}
    metrics = score(misses, parts, split)
    metrics |= judge(metrics, CONFIG, len(people))
    fits = np.exp(whole["balance"])
    metrics |= {
        f"fit.{name}": float(value)
        for name, value in zip(CONFIG["wide"], np.median(fits, axis=0), strict=True)
    }
    metrics |= dict(people=float(len(people)))
    write_bench(ROOT, CONFIG["bench"], metrics, curves)


if __name__ == "__main__":
    main()
