"""Do windows and neighbours bring the answer closer to the truth, and does the range still hold it? Records are simulated whose 100-year level is known. Writes `fits/judged.json`."""

import json
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context

import numpy as np
from iberia import CONFIG as SHARED
from iberia import (
    FIT,
    HERE,
    around,
    counted,
    load,
    same_law,
    says,
    thermometer,
    votes_of_windows,
    worth,
)
from pyrox_xtreme.extraction import temporal_block_maxima
from scipy.stats import genextreme, norm

from geobench.tutorials.climate import SimulatedClimate
from geobench.tutorials.runs import rms
from geobench.tutorials.settings import read_settings


CONFIG = read_settings(__file__)
PERIOD, RECORDS = SHARED["period"], CONFIG["records"]


def range_of(values, votes=None):
    """The 100-year level and the ends of its interval, on a coarser grid than the record's."""
    return says(values, votes, CONFIG["cells"])["level"]


def verdict(answers, truth):
    """How often the range holds the truth, how wide it is, and the typical error."""
    middle, low, high = np.array(answers).T
    return dict(
        inside=float(((low <= truth) & (truth <= high)).mean()),
        width=float(np.median(high - low)),
        error=rms(middle - truth),
    )


def in_time(season, rng):
    """One value a year against all windows of a year, for days with or without a season."""
    time = CONFIG["time"]
    days = thermometer()
    climate = SimulatedClimate(
        days.index.dayofyear.to_numpy(),
        days.to_numpy(),
        **{k: time[k] for k in ("season", "waves", "tail", "memory", "settle")},
    )
    year = FIT["window"]

    def draw(years):
        if season:  # the days outside the hot season are never the hottest
            all_days = np.full((years, year), -np.inf)
            first = time["season"][0] - 1
            all_days[:, first : first + len(climate.day)] = climate.draw(years, rng)
            return all_days
        # the scatter of an average hot day, all through the year, and one year runs into the next
        left = climate.draw_anomalies(1, years * year, rng).reshape(years, year)
        return climate.mean.mean() + climate.sd.mean() * left

    truth = np.quantile(
        np.concatenate([draw(time["part"]).max(1) for _ in range(time["parts"])]),
        1 - 1 / PERIOD,
    )
    answers = {"yearly": [], "all": [], "once": []}
    for _ in range(RECORDS):
        y = draw(time["years"])
        values, counts = votes_of_windows(y.ravel(), year, CONFIG["room"])
        answers["yearly"].append(range_of(y.max(1)))
        answers["all"].append(range_of(values, counts))
        answers["once"].append(range_of(values, counts / year))
    return dict(
        truth=float(truth), **{k: verdict(v, truth) for k, v in answers.items()}
    )


def in_space(rng):
    """One cell against its block, whose cells have one law and move together as those of the record do."""
    yearly = temporal_block_maxima(load(), "YS")
    block = around(yearly, SHARED["place"], SHARED["side"])
    own, many = around(yearly, SHARED["place"], 1)[:, 0], block.shape[1]
    law = genextreme.fit(
        same_law(block, own).ravel(), 0.2, loc=own.mean(), scale=own.std()
    )
    scores = norm.ppf((block.argsort(0).argsort(0) + 0.5) / len(block))
    root = np.linalg.cholesky(np.corrcoef(scores.T) + 1e-6 * np.eye(many))
    years, truth = CONFIG["space"]["years"], genextreme.isf(1 / PERIOD, *law)
    answers, found = {"one": [], "all": [], "places": [], "once": []}, []
    for _ in range(RECORDS):
        y = genextreme.ppf(norm.cdf(rng.standard_normal((years, many)) @ root.T), *law)
        found.append(worth(y))
        answers["one"].append(range_of(y[:, many // 2]))
        # equal values go into the law once, with their number
        values, counts = counted(np.round(y, CONFIG["space"]["digits"]), CONFIG["room"])
        for name, vote in (
            ("all", 1),
            ("places", found[-1] / many),
            ("once", 1 / many),
        ):
            answers[name].append(range_of(values, counts * vote))
    return dict(
        truth=float(truth),
        worth=float(np.mean(found)),
        cells=many,
        **{k: verdict(v, truth) for k, v in answers.items()},
    )


# each part has its own seed, so that they can run side by side
PARTS = {
    "season": lambda: in_time(True, np.random.default_rng(CONFIG["seed"])),
    "steady": lambda: in_time(False, np.random.default_rng(CONFIG["seed"] + 1)),
    "space": lambda: in_space(np.random.default_rng(CONFIG["seed"] + 2)),
}


def run(name):
    """One part, in a process of its own."""
    return PARTS[name]()


if __name__ == "__main__":
    with ProcessPoolExecutor(mp_context=get_context("spawn")) as pool:
        out = dict(zip(PARTS, pool.map(run, PARTS), strict=True))
    (HERE / "fits/judged.json").write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))
