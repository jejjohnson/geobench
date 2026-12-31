"""A log-Gaussian Cox process for the fires of one summer, by INLA, for tutorial 21.3.

pixi run dvc repro reports/xev-portugal-fires/dvc.yaml:fit_lgcp
"""

import json
import sys

import jax
import numpy as np
from cox import CONFIG as SHARED, NAMES, Cox, mean_rate, passes
from fires import CONFIG as BASIS, HERE, Land, features, fit_rate, gain, ranged, squares
from fit_covariates import with_level

from geobench.tutorials.figures import rounded
from geobench.tutorials.runs import run_jobs
from geobench.tutorials.settings import read_settings


CONFIG = read_settings(__file__)
FORMS = dict(field=("field",), both=("features", "field"))


def halves(land, fires):
    """The fires split in two by the toss of a coin: counts to learn from, and hidden ones.

    Fires with the same place share a coin, since that place is often the name of a village.
    """
    spot = np.unique(fires[["x", "y"]].to_numpy(), axis=0, return_inverse=True)[
        1
    ].ravel()
    coin = (
        np.random.default_rng(CONFIG["seed"]).random(spot.max() + 1) < CONFIG["part"]
    )[spot]
    return land.counts(fires[coin]), land.counts(fires[~coin])


def folds(land):
    """The fold that each cell is hidden in, by squares."""
    square = squares(land.middle, CONFIG["block"])
    order = np.random.default_rng(CONFIG["seed"]).permutation(square.max() + 1)
    return (order % CONFIG["folds"])[square], square


def job(kind, form, extra):
    """One fit in a process of its own: the mean and spread of the log rate where it's asked."""
    land = Land()
    fires = land.fires[land.fires.year == CONFIG["year"]]
    counts = land.counts(fires)
    if kind == "half":
        cox = Cox(land, use=FORMS[form])
        found = cox.fit(halves(land, fires)[0], part=CONFIG["part"])
        mean, sd = cox.log_rate(found)
        rates = (
            cox.draws(found, jax.random.key(CONFIG["seed"]), CONFIG["draws"])
            if form == "both"
            else np.empty(0)
        )
        boxes = squares(land.middle, CONFIG["boxes"])
        rates = np.array([np.bincount(boxes, r * land.area) for r in rates])
        return dict(mean=mean, sd=sd, boxes=rates)
    if kind == "square":
        cox, hidden = Cox(land, use=FORMS[form]), folds(land)[0] == extra
        found = cox.fit(counts, keep=~hidden)
        mean, sd = cox.log_rate(found, hidden)
        return dict(mean=mean, sd=sd)
    cox = Cox(land, use=FORMS[form])
    found = cox.fit(
        counts, strategy=CONFIG["strategy"], integration=CONFIG["integration"]
    )
    mean, sd = cox.log_rate(found)
    return dict(
        mean=mean, sd=sd, nodes=cox.nodes, points=len(found.theta_points)
    ) | table(found)


def table(found):
    """What the fit says about its few numbers: mean, spread, and 95 % range."""
    row = lambda s, i=(): [
        float(np.asarray(v)[i]) for v in (s.mean, s.sd, s.q025, s.q975)
    ]
    dials = found.hyperpar["field.range_sigma"]
    out = {k: row(v) for k, v in found.fixed.items()}
    return dict(
        dials=dict(reach=row(dials, 0), size=row(dials, 1)),
        slopes=out,
        evidence=float(found.log_marginal_likelihood),
    )


def main():
    land = Land()
    fires = land.fires[land.fires.year == CONFIG["year"]]
    counts, others = (
        land.counts(fires),
        land.counts(land.fires[land.fires.year != CONFIG["year"]]),
    )
    area, one = land.area, land.area.sum()
    train, test = halves(land, fires)
    fold, square = folds(land)
    print(int(train.sum()), "fires to learn from,", int(test.sum()), "hidden")

    tasks = [("year", "both", None), ("half", "both", None), ("half", "field", None)]
    tasks += [("square", f, k) for f in FORMS for k in range(CONFIG["folds"])]
    done = dict(
        zip(
            tasks,
            run_jobs(
                job, tasks, cores=CONFIG["workers"], tasks_per_process=CONFIG["tasks"]
            ),
            strict=True,
        )
    )

    X = with_level(features(land.table, land)[0])
    whole = np.ones(len(area), bool)

    def by_features(y, keep, part=1.0):
        return np.exp(X @ fit_rate(X[keep], y[keep], area[keep] * part)[0])

    def score(density, y, keep=whole):
        """Nats for each hidden fire over an even map, and the sum in each square."""
        log = np.where(keep, np.log(density / (density * area).sum() * one), 0)
        return np.bincount(square, y * log)

    # 1. half of the fires hidden
    rates = {
        name: mean_rate(
            done["half", name, None]["mean"], done["half", name, None]["sd"]
        )
        for name in FORMS
    }
    maps = {f"map {km:g}": land.smooth(train, km) for km in CONFIG["widths"]}
    past = {f"past {km:g}": land.smooth(others, km) for km in CONFIG["past"]}
    logs = {
        k: score(v, test)
        for k, v in (
            {"features": by_features(train, whole, CONFIG["part"])}
            | rates
            | maps
            | past
        ).items()
    }

    # 2. squares hidden, one fold after the other
    unseen = {name: np.zeros(len(area)) for name in ("features", *FORMS, *maps)}
    for k in range(CONFIG["folds"]):
        hidden = fold == k
        unseen["features"][hidden] = by_features(counts, ~hidden)[hidden]
        for name in FORMS:
            unseen[name][hidden] = mean_rate(
                done["square", name, k]["mean"], done["square", name, k]["sd"]
            )
        for km in CONFIG["widths"]:
            unseen[f"map {km:g}"][hidden] = land.filled(counts, km, ~hidden)[hidden]
    far = {k: score(v, counts) for k, v in unseen.items()}

    rng = np.random.default_rng(CONFIG["seed"])
    ends = CONFIG["quantiles"]
    again = [
        rng.integers(0, square.max() + 1, square.max() + 1)
        for _ in range(CONFIG["redraws"])
    ]
    n_test, n_all = np.bincount(square, test), np.bincount(square, counts)

    scores = {k: dict(half=ranged(v, n_test, again, ends)) for k, v in logs.items()}
    for k, v in far.items():
        scores[k]["squares"] = ranged(v, n_all, again, ends)
    for k, v in scores.items():
        print(k, v)
    pick = lambda rows, kind: max(
        (k for k in rows if k.startswith(kind)), key=lambda k: rows[k].sum()
    )
    lead = dict(
        both_over_features=ranged(logs["both"] - logs["features"], n_test, again, ends),
        both_over_field=ranged(logs["both"] - logs["field"], n_test, again, ends),
        both_over_map=ranged(
            logs["both"] - logs[pick(logs, "map")], n_test, again, ends
        ),
        both_over_past=ranged(
            logs["both"] - logs[pick(logs, "past")], n_test, again, ends
        ),
        far_both_over_features=ranged(
            far["both"] - far["features"], n_all, again, ends
        ),
        far_both_over_map=ranged(
            far["both"] - far[pick(far, "map")], n_all, again, ends
        ),
    )
    print(lead)

    # 3. the hidden half, box by box
    boxes = squares(land.middle, CONFIG["boxes"])
    seen = np.bincount(boxes, test)
    left = 1 - CONFIG["part"]
    flat = np.bincount(boxes, by_features(train, whole, CONFIG["part"]) * area) * left
    ours = done["half", "both", None]["boxes"] * left
    made = dict(
        features=rng.poisson(flat, (CONFIG["draws"], len(flat))), both=rng.poisson(ours)
    )
    cover = {}
    for k, m in made.items():
        lo, hi = np.quantile(m, ends, axis=0)
        big = m.mean(0) >= CONFIG["least"]
        cover[k] = dict(
            many=int(big.sum()),
            inside=int(((seen >= lo) & (seen <= hi))[big].sum()),
            chance=float(((m >= lo) & (m <= hi))[:, big].mean()),
        )
    print(cover)

    # 4. the fit to the whole summer
    fit = done["year", "both", None]
    beta, cov = fit_rate(X, counts, area)
    level = CONFIG["high"] * counts.sum() / one
    chance = passes(fit["mean"], fit["sd"], level)
    print({k: fit[k] for k in ("dials", "slopes", "evidence", "nodes", "points")})
    print(
        "features alone",
        beta.round(3),
        np.sqrt(np.diag(cov)).round(4),
        "mean rate",
        counts.sum() / one,
    )
    sure = CONFIG["sure"]
    out = dict(
        year=CONFIG["year"],
        fires=int(counts.sum()),
        train=int(train.sum()),
        test=int(test.sum()),
        **{k: fit[k] for k in ("dials", "slopes", "evidence", "nodes", "points")},
        alone=dict(
            slopes=rounded(beta[1:], 4), sd=rounded(np.sqrt(np.diag(cov))[1:], 5)
        ),
        names=NAMES,
        scores=scores,
        lead=lead,
        cover=cover,
        edge=SHARED["edge"],
        level=float(level),
        above=dict(
            sure=float(area[chance > sure].sum() / one),
            below=float(area[chance < 1 - sure].sum() / one),
            guess=float(area[np.exp(fit["mean"]) > level].sum() / one),
        ),
        gain=gain(
            mean_rate(fit["mean"], fit["sd"])
            / (mean_rate(fit["mean"], fit["sd"]) * area).sum(),
            counts,
            land,
        ),
        draws=CONFIG["draws"],
    )
    (HERE / "fits/lgcp.json").write_text(json.dumps(out))
    ground = X[:, 1:] @ np.array([fit["slopes"][k][0] for k in NAMES])
    # the level is fitted as a step from the middle of its prior
    base = BASIS["prior"]["middle"] + fit["slopes"]["intercept"][0]
    np.savez(
        HERE / "fits/lgcp.npz",
        mean=fit["mean"],
        sd=fit["sd"],
        field=fit["mean"] - ground - base,
        flat=X @ beta,
        chance=chance,
    )
    print(out["above"], out["gain"])


if __name__ == "__main__":
    sys.exit(main())
