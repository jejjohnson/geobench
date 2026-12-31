"""Tutorial 22.4: what the round and the stretched ETAS leave over, how much is usual, and which one is better where. Writes `fits/residuals.json`.

pixi run dvc repro reports/xev-italy-aftershocks/dvc.yaml:fit_residuals
"""

import json

import jax.numpy as jnp
import numpy as np
from etas import (
    AREA,
    CONFIG as SHARED,
    HERE,
    LABELS,
    MIDDLE,
    SMALLEST,
    all_quakes,
    bends,
    described,
    filled,
    fitted,
    loss,
    parts_of,
)
from quakes import DAYS, SEEN
from residuals import (
    EDGES,
    GIVEN,
    beta_below,
    chi_squares,
    counted,
    fit_small,
    made_year,
    pearson,
    views,
)
from scipy import stats

from geobench.tutorials.runs import run_jobs
from geobench.tutorials.settings import read_settings


CONFIG = read_settings(__file__)


def numbers_of(count):
    """The counts of every view as lists, and their Pearson residuals."""
    return {
        k: dict(
            came=np.round(a, 3).tolist(),
            expected=np.round(b, 4).tolist(),
            residual=np.round(pearson(a, b), 3).tolist(),
        )
        for k, (a, b) in views(count).items()
        if k != "both"
    }


def again(model, q, copy, keep=False):
    """A year without a mistake: made from the fitted numbers, and fitted again as ours is."""
    quakes, q = all_quakes(), np.array(q)
    rng = np.random.default_rng([CONFIG["seed"], copy])
    strong = quakes.those(quakes.size >= GIVEN)
    try:
        made = made_year(model, q, beta_below(quakes.size), strong, rng)
    except OverflowError:
        return dict(model=model, ran_away=True)
    refit = fit_small(model, made, q)
    count = counted(model, refit, made)
    out = dict(
        model=model,
        ran_away=False,
        many=len(made.time),
        checks=chi_squares(count),
        known=chi_squares(counted(model, q, made)),
        sectors=pearson(*count["sectors"]).tolist(),
        spans=pearson(*views(count)["spans"]).tolist(),
        rings=pearson(*count["rings"]).tolist(),
        worst=float(np.abs(pearson(*views(count)["coarse"])).max()),
    )
    if keep:
        out["shown"] = numbers_of(count)
    return out


def usual(runs, found):
    """How large each χ² usually is, and how often it's larger than ours without a mistake."""
    good = [r for r in runs if not r["ran_away"]]
    out = {}
    for name, value in found.items():
        for kind in ("checks", "known"):
            made = np.array([r[kind][name] for r in good])
            out.setdefault(name, dict(found=value))[kind] = dict(
                range=np.quantile(made, SHARED["range"]).tolist(),
                larger=float((1 + (made >= value).sum()) / (1 + len(made))),
            )
    return out


def log_rates(model, q, quakes, start):
    """The logarithm of the rate at each quake [1/day/km²]."""
    return np.asarray(parts_of(model, q, filled(quakes, start, DAYS))[0])[
        : len(quakes.time)
    ]


if __name__ == "__main__":
    quakes = all_quakes()
    data = filled(quakes, 0.0, DAYS, counts=quakes.size < GIVEN)
    early, late = filled(quakes, 0.0, SEEN), filled(quakes, SEEN, DAYS)
    fits, logs, counts = {}, {}, {}
    for model in CONFIG["models"]:
        q = fit_small(model, quakes, MIDDLE)
        fits[model] = q
        counts[model] = counted(model, q, quakes)
        logs[model] = log_rates(model, q, quakes, 0.0)
        use = LABELS[model]
        spread = np.linalg.inv(np.asarray(bends(q, model, data))[np.ix_(use, use)])
        errors = dict(zip((list(SHARED["priors"])[i] for i in use), np.sqrt(np.diag(spread)).tolist(), strict=True))
        first = fitted(model, early)
        here, _, expected = parts_of(model, first, late)
        views_of = views(counts[model])
        fits[model + " out"] = dict(
            numbers=described(model, q),
            errors=errors,
            loss=float(loss(q, model, data)),
            hidden=float(
                (np.asarray(here)[late.counts].sum() - float(expected)) / late.counts.sum()
            ),
            views=numbers_of(counts[model]),
            cells={k: int(a.size) for k, (a, _) in views_of.items()},
            small={k: float((b < CONFIG["few"]).mean()) for k, (_, b) in views_of.items()},
            textbook={
                k: float(stats.chi2.sf(v, views_of[k][0].size - len(use)))
                for k, v in chi_squares(counts[model]).items()
                if views_of[k][0].size > len(use)
            },
        )
    tasks = [
        (m, tuple(fits[m]), c, m == CONFIG["shown"]["model"] and c == CONFIG["shown"]["copy"])
        for m in CONFIG["models"]
        for c in range(CONFIG["copies"])
    ]
    runs = run_jobs(again, tasks, **CONFIG["jobs"])
    out = dict(
        small=int((quakes.size < GIVEN).sum()),
        given=int((quakes.size >= GIVEN).sum()),
        models={m: fits[m + " out"] for m in CONFIG["models"]},
        edges=[e.tolist() for e in EDGES],
    )
    for m in CONFIG["models"]:
        own = [r for r in runs if r["model"] == m]
        good = [r for r in own if not r["ran_away"]]
        out["models"][m].update(
            usual=usual(own, chi_squares(counts[m])),
            made=len(good),
            many=np.quantile([r["many"] for r in good], SHARED["range"]).tolist(),
            lines={
                k: np.quantile([r[k] for r in good], SHARED["range"], axis=0).tolist()
                for k in ("sectors", "spans", "rings")
            },
            worst=np.quantile([r["worst"] for r in good], SHARED["range"]).tolist(),
        )
    out["shown"] = next(r["shown"] for r in runs if "shown" in r)
    # the second model against the first one, cell by cell: Σ log λ₂ / λ₁ − (Λ₂ − Λ₁)
    one, two = CONFIG["models"]
    small = quakes.size < GIVEN
    gain = np.histogram2d(
        *quakes.place[small].T, EDGES, weights=(logs[two] - logs[one])[small]
    )[0]
    gain -= (counts[two]["fine"][1] - counts[one]["fine"][1]).sum(0)
    out["better"] = dict(cells=np.round(gain, 3).tolist(), total=float(gain.sum()))
    (HERE / "fits/residuals.json").write_text(json.dumps(out, indent=1))
    for m in CONFIG["models"]:
        o = out["models"][m]
        print(m, o["numbers"], o["errors"], o["loss"], o["hidden"], o["textbook"], o["cells"], o["made"], o["many"], o["worst"])
        for k, v in o["usual"].items():
            print("  ", k, v)
        for k in ("sectors", "rings", "spans"):
            print("  ", k, np.round(o["views"][k]["residual"], 1), "\\n", np.round(o["lines"][k], 1))
    print(out["better"]["total"])
