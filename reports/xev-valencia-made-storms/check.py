"""The questions of the page again, without either sampler: a number of storms for each hour of the year. Run by hand."""

import json

import numpy as np
from fit import answers
from made import HERE, clock, fitted

from geobench.tutorials.settings import read_settings


CONFIG = read_settings(__file__)
fit = json.loads((HERE / "fits/fit.json").read_text())["questions"]["fixed"]
hours = 365 * 24
ahead = np.asarray(clock(fitted(), hours)[1])
rng = np.random.default_rng(CONFIG["seed"])

# a Poisson number of storms in each hour, all years at once: only the hours that have some are kept
total = rng.poisson(np.diff(ahead) * CONFIG["years"])
hour = np.repeat(np.arange(hours), total)
year = rng.integers(CONFIG["years"], size=len(hour))
order = np.lexsort((hour, year))
year, times = year[order], (hour[order] + rng.random(len(hour))) / hours
place = np.arange(len(year)) - np.searchsorted(year, year)
rows = np.ones((CONFIG["years"], place.max() + 2))
mask = np.zeros(rows.shape, bool)
rows[year, place], mask[year, place] = times, True
found = answers(rows, mask)
for days, share in found["close"].items():
    print(days, "days:", round(share, 4), "samplers", round(fit["close"][days], 4))
    assert abs(share - fit["close"][days]) < CONFIG["close"]
print("October:", round(found["busy"], 4), "samplers", round(fit["busy"], 4))
assert abs(found["busy"] - fit["busy"]) < CONFIG["close"]
