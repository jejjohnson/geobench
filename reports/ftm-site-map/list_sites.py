"""The one list of chapter 23, `sites.csv`: a row for each place on 40 x 15 km that the
map, our finds or the published network has, with what each of them says about it."""

import csv
import json

import numpy as np
from fit_how_complete import chance_of
from fit_since import CONFIG as SINCE
from history import YEARS
from lists import CONFIG as LISTS, paired, three, together
from merging import HERE, METRE, lonlat, middles, scenes_of, sites
from read_dates import CONFIG as DATES, piece
from scipy.spatial import cKDTree
from scores import inside

from geobench.tutorials.settings import read_settings


CONFIG = read_settings(__file__)
COLUMNS = (
    "id",
    "longitude",
    "latitude",
    "width_m",
    "height_m",
    "on_open_map",
    "in_our_finds",
    "in_ramachandran",
    "pictures",
    "score",
    "chance_on_map",
    "first_year",
)


def first_years(at):
    """The first year that the model of 23.3 gives each place a pad; 0 if it has no
    history there, or never a pad."""
    with np.load(HERE / "fits/since.npz") as file:
        far, k = cKDTree(middles(file["boxes"])).query(at)
        pad = file["pad"][k] > SINCE["sure"]
    years = np.array([int(y) for y in YEARS])
    known = (far * METRE < CONFIG["near"]) & pad.any(1)
    return np.where(known, years[pad.argmax(1)], 0)


if __name__ == "__main__":
    ground = piece(DATES["field"])
    lists = three(ground)
    boxes, rows = together(lists)
    order = np.lexsort((boxes[:, 1], boxes[:, 0]))  # from north to south
    boxes, rows = boxes[order], rows[order]
    has, k = rows >= 0, rows[:, list(lists).index("finds")]
    at = middles(boxes)
    ours = sites(scenes_of(LISTS["year"]), line=LISTS["lowest"])
    law = json.loads((HERE / "fits/how_complete.json").read_text())["score"]["law"]
    kept = ours["score"] >= LISTS["line"]  # the finds of `three`, in its order
    kept &= inside(ours["boxes"], *ground)
    k = np.where(k >= 0, np.flatnonzero(kept)[k], -1)
    alone, low = np.flatnonzero(k < 0), np.flatnonzero(ours["score"] < LISTS["line"])
    weak = paired(boxes[alone], ours["boxes"][low])  # a weaker find, if there is one
    k[alone] = np.where(weak >= 0, low[weak], -1)
    days, score = (np.where(k >= 0, ours[n][k], 0) for n in ("days", "score"))
    chance = np.where(k >= 0, chance_of(score, law), 0)
    lon, lat = lonlat(at)
    high, wide = (boxes[:, 2:] - boxes[:, :2]).T * METRE
    first = first_years(at)
    with (HERE / "sites.csv").open("w", newline="") as file:
        out = csv.writer(file, lineterminator="\n")
        out.writerow(COLUMNS)
        for i in range(len(boxes)):
            out.writerow(
                [
                    f"site-{i + 1:04d}",
                    f"{lon[i]:.6f}",
                    f"{lat[i]:.6f}",
                    round(wide[i]),
                    round(high[i]),
                    *has[i].astype(int),
                    days[i],
                    f"{score[i]:.3f}",
                    f"{chance[i]:.2f}",
                    first[i] or "",
                ]
            )
    print(len(boxes), "places;", dict(zip(lists, has.sum(0).tolist(), strict=True)))
