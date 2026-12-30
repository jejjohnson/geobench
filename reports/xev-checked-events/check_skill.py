"""Checks of tutorial 18.4's counts: the matching against the largest matching of a graph, the scores against counts by hand, and the value of a forecast at its ends. Run by hand, seconds."""

import json

import numpy as np
from diagnostix.skill import contingency_table, probability_of_detection
from rain import CONFIG as RAIN
from scipy.sparse import csr_array
from scipy.sparse.csgraph import maximum_bipartite_matching
from skill import (
    HERE,
    by_start,
    chances,
    matched,
    measured,
    record,
    spells,
    starts,
    value,
)


# matched one to one, as many pairs as there can be
rng = np.random.default_rng(0)
for _ in range(300):
    warned, wet = rng.random(60) < rng.uniform(0.05, 0.5), rng.random(60) < 0.2
    late = int(rng.integers(0, 4))
    a, b = spells(warned)
    c, d = spells(wet)
    near = (c[None] <= b[:, None] + late) & (d[None] >= a[:, None] - late)
    most = (maximum_bipartite_matching(csr_array(near)) >= 0).sum() if near.size else 0
    assert matched(warned, wet, late) == (len(a), len(c), most)

# the first days of spells, by hand
wet = np.array([0, 1, 1, 0, 0, 1, 0, 1], bool)
warned = np.array([0, 0, 1, 1, 0, 1, 0, 0], bool)
assert starts(wet).tolist() == [False, True, False, False, False, True, False, True]
table = by_start(warned, wet, np.ones(8, bool))
# a day without a measurement: a warning that covers it stays one, and one that only covers it goes
there = np.array([0, 1, 1, 1, 0, 1, 1, 1], bool)
warned = np.array([1, 0, 0, 1, 1, 1, 0, 0], bool)
assert measured(warned, there).tolist() == [
    False,
    False,
    False,
    True,
    True,
    True,
    False,
    False,
]
counts = [
    int(v)
    for v in (table.hits, table.false_alarms, table.misses, table.correct_negatives)
]
assert counts == [1, 1, 2, 3]

# a perfect forecast is worth 1, and never or always warning at most 0
for ratio in (0.02, 0.1, 0.5):
    assert np.isclose(value(1.0, 0.0, 0.1, ratio), 1)
    assert max(value(0.0, 0.0, 0.1, ratio), value(1.0, 1.0, 0.1, ratio)) < 1e-12

# the gains are those of tutorial 16.4, up to its numbers for the same days
fit = json.loads((HERE / "fits/skill.json").read_text())
rain, days = record()
learn = np.asarray(days.year < 1990)
chance, gain = chances(rain, days, learn)
assert np.allclose([gain[k] for k in gain], [fit["gain"][k] for k in gain])
late = np.isfinite(rain) & ~learn
wet = rain[late] >= RAIN["wet"]
for k, p in chance.items():
    print(k, "expected", p[late].sum(), "came", wet.sum(), "gain", gain[k])
    hit = probability_of_detection(
        contingency_table(p[late] > fit["cuts"]["20"][k], wet)
    )
    assert np.isclose(hit, fit["day"]["20"][k]["hit"])
print("all good")
