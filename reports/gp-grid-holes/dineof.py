"""Which days are hidden under which clouds, and what DINEOF fills in there.

    pixi run dvc repro reports/gp-grid-holes/dvc.yaml:dineof

The 40 days that were seen best are hidden in four rounds of ten. Each gets the clouds of a day drawn at random, so the
holes have the size and the shape of real ones.

Writes `fits/dineof.npz`: `filled` (rounds, days, places), zero on days that DINEOF leaves out, and `chosen`.
"""

import json
from multiprocessing import Pool

import numpy as np
from model import HERE, bay, centred

from geobench.tutorials.settings import read_settings


CONFIG = read_settings(__file__)


ROUNDS, EACH = CONFIG["rounds"], CONFIG["each"]
CLOUDED = CONFIG[
    "clouded"
]  # the share of the day's readings that borrowed clouds may hide
RANKS, FILTERS = (
    range(*CONFIG["ranks"]),
    CONFIG["filters"],
)  # patterns, and the reach of the filter in days


def rounds(table):
    """For each round, which readings are hidden: (rounds, days, places)."""
    rng = np.random.default_rng(CONFIG["seed"])
    seen = np.isfinite(table)
    best = np.argsort(-seen.sum(1))[: ROUNDS * EACH]
    hidden = np.zeros((ROUNDS, *seen.shape), bool)
    for i, day in enumerate(rng.permutation(best)):
        while True:
            other = rng.integers(len(seen))
            under = seen[day] & ~seen[other]
            if (
                other != day
                and CLOUDED[0] <= under.sum() / seen[day].sum() <= CLOUDED[1]
            ):
                break
        hidden[i // EACH, day] = under
    return hidden


def smooth(days, reach):
    """The filter of Alvera-Azcárate et al. (2009): a diffusion in time that reaches 2 pi sqrt(0.01 steps) days."""
    if not reach:
        return np.eye(days)
    step = np.eye(days) * 0.98 + 0.01 * (np.eye(days, k=1) + np.eye(days, k=-1))
    step[0, 0] = step[-1, -1] = 0.99
    return np.linalg.matrix_power(step, round((reach / (2 * np.pi)) ** 2 / 0.01))


def patterns(sheet, seen, filled, rank, blur, most=300, still=1e-3):
    """Fill the holes with the first `rank` patterns of the table, and again, until the holes don't change any more."""
    size = sheet[seen].std()
    for _ in range(most):
        _, vectors = np.linalg.eigh(blur @ (filled @ filled.T) @ blur)
        keep = vectors[:, -rank:]
        new = np.where(seen, sheet, keep @ (keep.T @ filled))
        change = np.sqrt(np.mean((new - filled)[~seen] ** 2)) / size
        filled = new
        if change < still:
            break
    return filled


def dineof(sheet, seen, seed):
    """DINEOF (Beckers and Rixen, 2003): the number of patterns and the filter are those that predict held-out clouds best."""
    rng = np.random.default_rng(seed)
    days = np.flatnonzero(
        seen.mean(1) > 0.05
    )  # DINEOF leaves out days with nearly nothing on them
    sheet, seen = np.where(seen, sheet, 0.0)[days], seen[days]
    check = np.zeros_like(seen)
    while check.sum() < 0.03 * seen.sum():
        day, other = rng.integers(len(days), size=2)
        under = seen[day] & ~seen[other]
        if 0.1 < under.sum() / seen[day].sum() < 0.9:
            check[day] = under
    left = seen & ~check
    errors = {}
    for reach in FILTERS:
        blur, filled = smooth(len(days), reach), np.where(left, sheet, 0.0)
        for rank in RANKS:
            filled = patterns(sheet, left, filled, rank, blur)
            errors[rank, reach] = float(np.sqrt(np.mean((filled - sheet)[check] ** 2)))
    rank, reach = min(errors, key=errors.get)
    blur, filled = smooth(len(days), reach), np.where(seen, sheet, 0.0)
    for r in range(1, rank + 1):
        filled = patterns(sheet, seen, filled, r, blur)
    return (
        days,
        filled,
        {"patterns": rank, "filter": reach, "held_out": errors[rank, reach]},
    )


def one_round(job):
    r, table = job
    sheet, _ = centred(table)
    days, filled, chosen = dineof(sheet, np.isfinite(sheet), r)
    whole = np.zeros_like(sheet)
    whole[days] = filled
    return whole, chosen


if __name__ == "__main__":
    table, _, _ = bay()
    with Pool(ROUNDS) as pool:
        found = pool.map(
            one_round,
            [
                (r, np.where(under, np.nan, table))
                for r, under in enumerate(rounds(table))
            ],
        )
    (HERE / "fits").mkdir(exist_ok=True)
    chosen = [one for _, one in found]
    np.savez_compressed(
        HERE / "fits" / "dineof.npz",
        filled=np.array([one for one, _ in found], np.float32),
        chosen=json.dumps(chosen),
    )
    print(chosen)
