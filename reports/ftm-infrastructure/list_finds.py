"""The finds of 22.4 as a table, `detected.csv`, for the chapters that follow:
every pad that a network found on ground it never learned from, with its place."""

import csv

import numpy as np
from fields import CONFIG as FIELDS, FETCH, HERE, Field
from fit_country import home_line
from fit_where import found
from pyproj import Transformer
from scores import matched

from geobench.tutorials.settings import read_settings


CONFIG = read_settings(__file__)


if __name__ == "__main__":
    name, unit = "delaware", FIELDS["unit"]
    field, place = Field(name), FETCH["fields"][name]
    boxes, scores = found(CONFIG["net"])
    keep = scores >= home_line(CONFIG["net"])
    boxes, scores = boxes[keep], scores[keep]
    on_map = matched(boxes, field.boxes) >= 0
    row, column = (boxes[:, :2] + boxes[:, 2:]).T / 2
    to = Transformer.from_crs(place["epsg"], 4326, always_xy=True)
    lon, lat = to.transform(
        place["corner"][0] + unit * column, place["corner"][1] - unit * row
    )
    high, wide = (boxes[:, 2:] - boxes[:, :2]).T * unit
    with (HERE / "detected.csv").open("w", newline="") as file:
        out = csv.writer(file, lineterminator="\n")
        out.writerow(
            [
                "id",
                "longitude",
                "latitude",
                "width_m",
                "height_m",
                "score",
                "on_open_map",
            ]
        )
        for k in range(len(boxes)):
            out.writerow(
                [
                    f"find-{k + 1:04d}",
                    f"{lon[k]:.6f}",
                    f"{lat[k]:.6f}",
                    round(wide[k]),
                    round(high[k]),
                    f"{scores[k]:.3f}",
                    int(on_map[k]),
                ]
            )
    print(
        len(boxes),
        "finds,",
        int(on_map.sum()),
        "on the open map",
        np.round([lon.min(), lat.min(), lon.max(), lat.max()], 3),
    )
