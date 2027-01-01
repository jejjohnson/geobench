"""The numbers of tutorial 24.2: who is behind a plume, or nobody on the map."""

import numpy as np
from air import Footprints
from field import Field, wrapped
from which import (
    CONFIG as SHARED,
    bands,
    footprint_matrix,
    head,
    inverted,
    nearest,
    ranked,
    read_cases,
    save,
    strongest,
    upwind,
)

from geobench.tutorials.runs import run_jobs
from geobench.tutorials.settings import read_settings


CONFIG = read_settings(__file__)


def judge(name, part, parts):
    """What each way says about every picture of one part of a set."""
    field, footprints = Field(), Footprints()
    cases = read_cases(name)[part::parts]
    return dict(name=name, part=part, of=[one(c, field, footprints) for c in cases])


def one(case, field, footprints):
    matrix = footprint_matrix(
        field.sites, float(case["told_turn"]), float(case["told_wind"]), footprints
    )
    rates, bars = inverted(matrix, case["seen"])
    return dict(
        nearest=nearest(field.sites, strongest(case)),
        upwind=upwind(field.sites, case),
        head=nearest(field.sites, head(case)),
        linear=int(rates.argmax()),
        rates=rates,
        bars=bars,
        chance=ranked(case, field),
        closed=ranked(case, field, nobody=0.0),
    )


def reliability(said, right, weight):
    """How often the best answer is right, by the chance it gets."""
    edges = np.array(CONFIG["bins"])
    place = np.clip(np.digitize(said, edges) - 1, 0, len(edges) - 2)
    total = np.bincount(place, weight, len(edges) - 1)
    with np.errstate(invalid="ignore"):
        return dict(
            said=(np.bincount(place, weight * said, len(edges) - 1) / total).tolist(),
            held=(np.bincount(place, weight * right, len(edges) - 1) / total).tolist(),
            count=np.bincount(place, minlength=len(edges) - 1).tolist(),
        )


if __name__ == "__main__":
    sets = {name: read_cases(name) for name in ("sites", "nobody")}
    done = run_jobs(judge, [(name, k, 4) for name in sets for k in range(4)])
    made = {name: [None] * len(cases) for name, cases in sets.items()}
    for d in done:
        made[d["name"]][d["part"] :: 4] = d["of"]
    truth = np.array([int(c["site"]) for c in sets["sites"]])
    share = {}
    for way in ("nearest", "upwind", "head", "linear"):
        share[way] = float(np.mean([m[way] for m in made["sites"]] == truth))
    best = lambda name, way: np.array([m[way].argmax() - 1 for m in made[name]])
    top = lambda name, way: np.array([m[way].max() for m in made[name]])
    # one leak in five is on no map, as the prior has it
    missing = SHARED["nobody"]
    rule = {}
    for way in ("chance", "closed"):
        right = np.append(best("sites", way) == truth, best("nobody", way) == -1)
        said = np.append(top("sites", way), top("nobody", way))
        weight = np.append(
            np.full(len(truth), (1 - missing) / len(truth)),
            np.full(len(made["nobody"]), missing / len(made["nobody"])),
        )
        innocent = (best("nobody", way) >= 0)[:, None] & (
            top("nobody", way)[:, None] > np.array(CONFIG["sure"])
        )
        rule[way] = dict(
            right=float((weight * right).sum()),
            on_map=float(np.mean(best("sites", way) == truth)),
            found_nobody=float(np.mean(best("nobody", way) == -1)),
            innocent=innocent.mean(0).tolist(),
            reliable=reliability(said, right, weight),
            in_three=float(
                np.mean(
                    [
                        t + 1 in np.argsort(m[way])[-3:]
                        for m, t in zip(made["sites"], truth, strict=True)
                    ]
                )
            ),
        )
    wrong = np.degrees(
        np.abs([wrapped(c["told_turn"] - c["turn"]) for c in sets["sites"]])
    )
    halves = bands(wrong)
    by_wind = {
        way: [
            float(np.mean((np.array([m[way] for m in made["sites"]]) == truth)[h]))
            for h in halves
        ]
        for way in share
    } | dict(
        chance=[float(np.mean((best("sites", "closed") == truth)[h])) for h in halves]
    )
    shown = []
    for name, count in CONFIG["shown"].items():
        low, high = CONFIG["middle"]
        both = zip(sets[name], made[name], strict=True)
        inside = lambda c, low=low, high=high: (
            (c["place"] > low) & (c["place"] < high)
        ).all()
        for case, m in [b for b in both if inside(b[0])][:count]:
            shown.append(
                {
                    k: float(case[k])
                    for k in ("rate", "turn", "wind", "told_turn", "told_wind")
                }
                | dict(
                    site=int(case["site"]),
                    place=case["place"].tolist(),
                    seen=case["seen"].tolist(),
                    strongest=strongest(case).tolist(),
                    **{w: int(m[w]) for w in share},
                    **{w: m[w].tolist() for w in ("rates", "bars", "chance", "closed")},
                )
            )
    save(
        "which",
        share=share,
        rule=rule,
        by_wind=by_wind,
        winds=[int(h.sum()) for h in halves],
        shown=shown,
    )
    print(
        share,
        {k: {a: b for a, b in v.items() if a != "reliable"} for k, v in rule.items()},
    )
    print(
        by_wind,
        [int(h.sum()) for h in halves],
        rule["chance"]["reliable"],
        rule["closed"]["reliable"],
    )
