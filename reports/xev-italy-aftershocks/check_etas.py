"""The numbers of tutorials 22.3 and 22.4 by another way. Run by hand, after the fits:

    cd reports/xev-italy-aftershocks && env PYTHONPATH=../../src:../xev-central-italy uv run python check_etas.py
"""

import json

import jax.numpy as jnp
import numpy as np
from etas import (
    HERE,
    NAMES,
    WINDOW,
    all_quakes,
    described,
    filled,
    laws,
    log_likelihood,
    make,
    parts,
    slope_of_sizes,
)
from pyrox_xtreme.point_processes import RectangularDomain, TemporalDomain
from pyrox_xtreme.point_processes.operators import SpatioTemporalHawkes
from quakes import DAYS
from residuals import GIVEN, beta_below, counted, fit_small, made_year

from geobench.tutorials.settings import read_settings


BLIND = read_settings(HERE / "fit_residuals_study.py")["blind"]


if __name__ == "__main__":
    fit = json.loads((HERE / "fits/etas.json").read_text())
    quakes = all_quakes()
    year = filled(quakes, 0.0, DAYS)
    best = np.array([fit["search"][k] for k in NAMES])

    # the first step of the ladder is pyrox-xtreme's process
    q = np.array(best)
    q[[0, 1, 2, 5]] = np.log([0.55, 0.8, 0.32, 2.76])
    law = laws("library", jnp.asarray(q), jnp.asarray(year.size))
    process = SpatioTemporalHawkes(
        law.background / np.prod(np.diff(WINDOW)),
        law.children[0],
        1 / law.c,
        jnp.sqrt(law.wide[0]),
        RectangularDomain(jnp.asarray(WINDOW[:, 0]), jnp.asarray(WINDOW[:, 1])),
        TemporalDomain(0.0, DAYS),
    )
    theirs = float(process.log_prob(year.place, year.time, year.real))
    ours = float(log_likelihood("library", jnp.asarray(q), year))
    print("pyrox-xtreme", theirs, "ours", ours)
    assert abs(theirs - ours) < 0.5

    # the expected quakes: the closed form, and the cells of 22.4 added up
    for model in ("etas", "stretched"):
        closed = float(parts(model, jnp.asarray(best), year)[2])
        cells = counted(model, best, quakes)["fine"][1].sum()
        print(model, "expected", closed, "in the cells", cells)
        assert abs(cells / closed - 1) < 0.01

    # made quakes: the mean count of a day after a known past is the integral of the rate
    rng, day = np.random.default_rng(0), 77.0
    past = quakes.those(quakes.time < day)
    beta = slope_of_sizes(quakes.size)
    soon = 0.002  # days: so short that grandchildren hardly matter
    many = [len(make("stretched", best, beta, past, day, day + soon, rng).time) for _ in range(20000)]
    window = filled(past, day, day + soon)
    direct = float(parts("stretched", jnp.asarray(best), window)[2])
    print("made", np.mean(many), "expected without grandchildren", direct)
    assert abs(np.mean(many) / direct - 1) < 0.08

    # quakes lost in the hours after a large one: the fit lets the children come later (a smaller exponent)
    q, strong = fit_small("etas", quakes, best), quakes.those(quakes.size >= GIVEN)
    for seed in range(3):
        rng = np.random.default_rng([4, seed])
        made = made_year("etas", q, beta_below(quakes.size), strong, rng)
        after = made.time[:, None] - strong.time
        soon = ((after > 0) & (after < BLIND["days"])).any(1) & (made.size < GIVEN)
        some = made.those(~soon | (rng.random(len(soon)) >= BLIND["share"]))
        fade = [described("etas", fit_small("etas", m, q))["fade"] for m in (made, some)]
        print("exponent with all quakes and with some lost", fade)
        assert fade[1] < fade[0]
