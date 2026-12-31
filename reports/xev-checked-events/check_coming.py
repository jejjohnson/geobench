"""Checks of tutorial 18.2's laws: the count to come against made seasons and against the sum over the grid, and the wait against the count. Run by hand, seconds."""

import json

import numpy as np
from coming import CONFIG, HERE, Belief, believed, hurricanes, quiet, to_come, totals
from pyrox_xtreme.point_processes.primitives import hpp_predict_count
from scipy import stats


fit = json.loads((HERE / "fits/coming.json").read_text())
table = hurricanes()
counts = totals(table)
assert counts.sum() == len(table) == fit["hurricanes"]
assert table.day.between(0, 366).mean() > 0.99

# with one rate and seasons that are alike, the count to come is Poisson
sure = Belief(np.array([6.6]), np.array([1e9]), np.array([1.0]))
law = to_come(sure, 3, 0.4, 0.6)
mean = float(hpp_predict_count(0.4, 1.0, 6.6))
assert np.allclose(
    law, stats.poisson.pmf(np.arange(CONFIG["most"] + 1), mean), atol=1e-6
)

# seasons that differ: made seasons that had 4 hurricanes in the first 40 % of the season
rng = np.random.default_rng(0)
level, alike = 6.6, 5.0
active = rng.gamma(alike, 1 / alike, 2_000_000)
early, late = rng.poisson(active * level * 0.4), rng.poisson(active * level * 0.6)
one = Belief(np.array([level]), np.array([alike]), np.array([1.0]))
law = to_come(one, 4, 0.4, 0.6)
made = np.bincount(late[early == 4], minlength=20)[:20] / (early == 4).sum()
print("largest difference to made seasons", np.abs(law[:20] - made).max())
assert np.abs(law[:20] - made).max() < 0.005

# the posterior: the mean rate is near the mean count, and the law of a season adds up to one
belief = believed(counts)
print("hurricanes a season", belief.weight @ belief.level, counts.mean())
assert abs(belief.weight @ belief.level - counts.mean()) < 0.1
assert abs(to_come(belief, 0, 0.0, 1.0).sum() - 1) < 1e-6
assert np.isclose(quiet(belief, 2, 0.3, 0.2), to_come(belief, 2, 0.3, 0.2)[0])
# a season that has shown more than usual expects more
many = [to_come(belief, n, 0.5, 0.5) @ np.arange(CONFIG["most"] + 1) for n in (1, 3, 8)]
print("mean to come after 1, 3 and 8 so far", many)
assert many[0] < many[1] < many[2]
print("all good")
