"""Hide a strip as wide as the gap between two passes, predict it from the rest of the day, and move the strip.

    pixi run dvc repro reports/gp-dust-gaps/dvc.yaml:hide

The settings of every way are those that fit the day before best, so the hidden readings had no part in them.
A strip counts if enough of it was seen, and the sea on both sides too.

Writes `fits/hidden.npz`, a row per hidden reading, and `fits/hidden.json`, the sums.
"""

import json
import time

import numpy as np
from cores import share
from model import EAST_KM, HERE, WAYS, inducing, predict, read
from scipy.spatial import cKDTree

from geobench.tutorials.runs import rms
from geobench.tutorials.settings import read_settings


CONFIG = read_settings(__file__)


DAYS = range(*CONFIG["days"])
WIDTH = CONFIG["width"]  # degrees, 1,270 km
STARTS = CONFIG["starts"]
HIDDEN, BESIDE = (
    CONFIG["hidden"],
    CONFIG["beside"],
)  # the fewest readings in a strip, and in the degree on each side of it
EDGES = CONFIG["edges"]  # km to the nearest reading that is left


def between(rest, hidden, start):
    """The straight line, at every latitude, from the readings on the west side of the strip to those on the east side."""
    sides = []
    for west in (start - 1, start + WIDTH):
        beside = (rest.lon >= west) & (rest.lon < west + 1)
        close = np.abs(hidden.lat[:, None] - rest.lat[beside]) <= 0.5
        count = close.sum(1)
        sides.append(
            np.where(count > 0, close @ rest.y[beside] / np.maximum(count, 1), np.nan)
        )
    west, east = sides
    part = (hidden.lon - start) / WIDTH
    line = (1 - part) * west + part * east
    # one side alone where the other one was not seen, and the mean of the day where neither was
    return np.nan_to_num(
        np.where(np.isnan(line), np.where(np.isnan(west), east, west), line)
    )


def one(task):
    number, start = task
    began = time.time()

    def inside(lon, lat):
        return (lon >= start) & (lon < start + WIDTH)

    whole = read(number)
    counts = [
        np.sum((whole.lon >= a) & (whole.lon < b))
        for a, b in (
            (start - 1, start),
            (start, start + WIDTH),
            (start + WIDTH, start + WIDTH + 1),
        )
    ]
    if counts[1] < HIDDEN or min(counts[0], counts[2]) < BESIDE:
        return None
    hidden, rest = (
        read(number, keep=inside),
        read(number, keep=lambda lon, lat: ~inside(lon, lat)),
    )
    truth = hidden.y + hidden.mean - rest.mean
    table = {
        "day": np.full(len(truth), number),
        "start": np.full(len(truth), start),
        "lon": hidden.lon,
        "lat": hidden.lat,
        "truth": truth,
    }
    table["far"] = cKDTree(rest.x).query(hidden.x)[0]
    table["mean"], table["line"] = np.zeros(len(truth)), between(rest, hidden, start)
    for way, (M, m) in WAYS.items():
        s = next(
            row["settings"]
            for row in FITS
            if row["way"] == way and row["day"] == number - 1
        )
        table[way], variance = predict(s, inducing(M), m, rest.x, rest.y, hidden.x)
        table[way + "_bar"] = np.sqrt(variance + s["noise"] ** 2)
    print(number, start, len(truth), f"{time.time() - began:.0f} s", flush=True)
    return table


FITS = json.loads((HERE / "fits/settings.json").read_text())


def main():
    parts = [
        part
        for part in share(one, [(number, start) for number in DAYS for start in STARTS])
        if part is not None
    ]
    table = {name: np.concatenate([part[name] for part in parts]) for name in parts[0]}
    np.savez_compressed(
        HERE / "fits/hidden.npz",
        **{name: column.astype(np.float32) for name, column in table.items()},
    )

    names = ("mean", "line", *WAYS)
    apart = len(
        np.unique(np.stack([table["day"], table["lon"], table["lat"]]), axis=1).T
    )  # the strips overlap
    sums = {
        "width_km": WIDTH * EAST_KM,
        "strips": len(parts),
        "readings": len(table["truth"]),
        "different_readings": apart,
        "edges": EDGES,
        "ways": {},
    }
    bins = [
        (table["far"] >= a) & (table["far"] < b)
        for a, b in zip(EDGES, EDGES[1:], strict=False)
    ]
    sums["in_bins"] = [int(rows.sum()) for rows in bins]
    for name in names:
        gap = table[name] - table["truth"]
        row = {
            "error": rms(gap),
            "by_distance": [rms(gap[rows]) if rows.any() else None for rows in bins],
        }
        row["by_strip"] = [rms(part[name] - part["truth"]) for part in parts]
        if name in WAYS:
            row["inside"] = float(np.mean(np.abs(gap) < 2 * table[name + "_bar"]))
            row["inside_by_distance"] = [
                float(np.mean((np.abs(gap) < 2 * table[name + "_bar"])[rows]))
                if rows.any()
                else None
                for rows in bins
            ]
        sums["ways"][name] = row
    sums["by"] = [
        {
            "day": int(part["day"][0]),
            "start": float(part["start"][0]),
            "readings": len(part["truth"]),
        }
        for part in parts
    ]
    (HERE / "fits/hidden.json").write_text(json.dumps(sums, indent=1) + "\n")
    for name, row in sums["ways"].items():
        print(
            name,
            round(row["error"], 3),
            round(row.get("inside", 0), 3),
            [value and round(value, 3) for value in row["by_distance"]],
        )


if __name__ == "__main__":
    main()
