"""The figures of tutorial 18.4, from the saved scores. The chances are fitted again, which takes seconds, so that a season can be drawn day by day.

pixi run dvc repro reports/xev-checked-events/dvc.yaml:draw_skill
"""

import json

import numpy as np
from rain import CONFIG as RAIN
from skill import CONFIG as RULES, FORECASTERS, HERE, chances, record

from geobench.tutorials.figures import rounded
from geobench.tutorials.pages import write_page
from geobench.tutorials.settings import read_settings


CONFIG = read_settings(__file__)
FITTED = read_settings(HERE / "fit_skill.py")
REPORTS = HERE.parent
BENCH = "valencia-wet-warnings"
FIGURES = {
    "days": "One autumn of warnings",
    "play": "Be the forecaster",
    "rules": "Three ways to count",
    "worth": "What a warning is worth",
}


def season(name, first, last, rain, days, chance, cuts):
    """The rain, and which days each forecaster warned, over some months."""
    some = np.asarray((days >= first) & (days <= last))
    if not np.isfinite(rain[some]).all():
        raise ValueError(f"{name} has days without a measurement")
    return dict(
        name=name,
        first=int(days[some][0].dayofyear) - 1,
        rain=rounded(rain[some], 1),
        warned={
            k: "".join("01"[int(p > cuts[k])] for p in chance[k][some]) for k in chance
        },
    )


if __name__ == "__main__":
    fit = json.loads((HERE / "fits/skill.json").read_text())
    rain, days = record()
    learn = np.asarray(days.year < RULES["learn_until"])
    chance, _ = chances(rain, days, learn)
    usual = str(FITTED["usual"])
    point = lambda row: rounded([row["hit"], row["right"]], 3)
    data = dict(
        wet=RAIN["wet"],
        usual=FITTED["usual"],
        spells=fit["spells"],
        seasons=[
            season(*w, rain, days, chance, fit["cuts"][usual])
            for w in CONFIG["windows"]
        ],
        # hit rate and share of warnings that are right, by four rules
        rules=dict(
            day={k: point(fit["day"][usual][k]) for k in FORECASTERS},
            near={k: point(fit["spell"][str(CONFIG["late"])][k]) for k in FORECASTERS},
            first={k: point(fit["start"][usual][k]) for k in FORECASTERS},
            ready={k: point(fit["ready"][k]) for k in FORECASTERS},
        ),
        ratios=rounded(fit["ratios"], 4),
        worth={k: rounded(fit["worth"][k], 3) for k in FORECASTERS},
        fixed={k: rounded(np.maximum(fit["fixed"][k], -9), 3) for k in FORECASTERS},
        toy=CONFIG["toy"],
    )
    print(
        write_page(
            HERE,
            "skill",
            "xev_event_skill.md",
            REPORTS.parent / "docs/apps/browser/data" / BENCH,
            FIGURES,
            data,
            drawing=[HERE / "skill.js"],
            borrowed={
                REPORTS / "gp-many-functions/many.js": ("range", "spaced", "choose"),
                REPORTS / "gp-red-tide/zoo.js": ("quiet",),
            },
        )
    )
