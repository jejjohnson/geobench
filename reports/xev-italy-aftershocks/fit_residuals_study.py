"""Tutorial 22.4: which residual finds which mistake? Made years whose mistake is known, looked at in six ways. Writes `fits/residuals_study.json`.

pixi run dvc repro reports/xev-italy-aftershocks/dvc.yaml:fit_residuals_study
"""

import json

import numpy as np
from etas import HERE, MIDDLE, all_quakes
from residuals import GIVEN, beta_below, chi_squares, counted, fit_small, made_year

from geobench.tutorials.runs import run_jobs
from geobench.tutorials.settings import read_settings


CONFIG = read_settings(__file__)
# the model that makes the year, and the one that is fitted to it
CASES = {
    "nothing": ("etas", "etas"),
    "direction": ("stretched", "etas"),
    "far": ("etas", "normal"),
    "sizes": ("etas", "cloud"),
    "blind": ("etas", "etas"),
}


def one(case, truth, fit, q, start, copy):
    """The χ² of each view for one made year."""
    quakes, q = all_quakes(), np.array(q)
    rng = np.random.default_rng([CONFIG["seed"], copy])
    strong = quakes.those(quakes.size >= GIVEN)
    try:
        made = made_year(truth, q, beta_below(quakes.size), strong, rng)
    except OverflowError:
        return dict(case=case, fit=fit, ran_away=True)
    if case == "blind":
        after = made.time[:, None] - strong.time
        soon = ((after > 0) & (after < CONFIG["blind"]["days"])).any(1)
        lost = soon & (made.size < GIVEN) & (rng.random(len(soon)) < CONFIG["blind"]["share"])
        made = made.those(~lost)
    refit = fit_small(fit, made, start)
    return dict(
        case=case, fit=fit, ran_away=False, checks=chi_squares(counted(fit, refit, made))
    )


if __name__ == "__main__":
    quakes = all_quakes()
    models = sorted({m for pair in CASES.values() for m in pair})
    best = {m: tuple(fit_small(m, quakes, MIDDLE)) for m in models}
    # a year without a mistake for each fitted model gives the limits
    pairs = {f"right {fit}": (fit, fit) for _, fit in CASES.values()} | CASES
    tasks = [
        # other seeds than the years that the limits come from
        (name, truth, fit, best[truth], best[fit], copy + 10**6 * (name in CASES))
        for name, (truth, fit) in pairs.items()
        for copy in range(CONFIG["copies"])
    ]
    runs = run_jobs(one, tasks, **CONFIG["jobs"])
    table = lambda name: [r["checks"] for r in runs if r["case"] == name and not r["ran_away"]]
    found, limits = {}, {}
    for name, (_, fit) in CASES.items():
        right = table(f"right {fit}")
        limits[fit] = {
            k: float(np.quantile([r[k] for r in right], CONFIG["level"])) for k in right[0]
        }
        found[name] = {
            k: float(np.mean([r[k] > limit for r in table(name)]))
            for k, limit in limits[fit].items()
        }
    out = dict(
        found=found,
        limits=limits,
        made={name: len(table(name)) for name in pairs},
        copies=CONFIG["copies"],
    )
    (HERE / "fits/residuals_study.json").write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))
