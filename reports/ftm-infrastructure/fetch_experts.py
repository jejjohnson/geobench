"""Pads that people drew on sharper pictures, and those that a published network found,
in the American fields: cut from the data of Ramachandran et al. (2024)."""

import csv
import io
import json
import sys
import zipfile
from pathlib import Path

import numpy as np
import shapely
from fields import CONFIG as FIELDS, FETCH, HERE
from pyproj import Transformer

from geobench.core.download import download
from geobench.tutorials.settings import read_settings


CONFIG = read_settings(__file__)


def rows(archive, name):
    """The rows of a table in the archive."""
    csv.field_size_limit(10**9)
    with archive.open(f"permian_denver_data/{name}") as file:
        yield from csv.DictReader(io.TextIOWrapper(file, "utf-8"))


def cut(archive, name, basin):
    """What the archive has in a field: for each labelled picture its outline and the
    boxes of its pads, and the boxes that the network found with their scores, all as
    (top, left, bottom, right) in pixels of the field, and the middles of its tanks."""
    place = FETCH["fields"][name]
    to = Transformer.from_crs(4326, place["epsg"], always_xy=True)
    unit = FIELDS["unit"]
    (x0, y0), side = place["corner"], place["side"] * 100

    def box(shape):
        x, y = to.transform(*shapely.get_coordinates(shapely.from_wkt(shape)).T)
        left, right = (x.min() - x0) / unit, (x.max() - x0) / unit
        return np.array([(y0 - y.max()) / unit, left, (y0 - y.min()) / unit, right])

    within = lambda b: min(b[:2]) >= 0 and max(b[2:]) <= side
    pictures = []
    for row in rows(archive, "training/well-pad_dataset.csv"):
        if row["basin"] != basin or not within(whole := box(row["extent_image"])):
            continue
        high, wide = whole[2:] - whole[:2]
        scale = np.array([high, wide, high, wide]) / CONFIG["pixels"]
        corner = whole[[0, 1, 0, 1]]
        marks = json.loads(row["annotations_image"].replace("'", '"'))
        pads = [corner + np.array(m["bbox"])[[1, 0, 3, 2]] * scale for m in marks]
        pictures.append(
            dict(
                box=whole.round(2).tolist(),
                pads=[p.round(2).tolist() for p in pads],
                source=row["source"],
            )
        )
    found = []
    for row in rows(archive, f"deployment/{basin}_well_pads.csv"):
        b = box(row["geometry"])
        if within(b):
            found.append([*b.round(2).tolist(), round(float(row["bbox_score"]), 3)])
    tanks = [
        box(row["geometry"])
        for row in rows(archive, f"deployment/{basin}_storage_tanks.csv")
    ]
    tanks = [
        [round((b[0] + b[2]) / 2, 2), round((b[1] + b[3]) / 2, 2)]
        for b in tanks
        if within(b)
    ]
    return dict(pictures=pictures, found=found, tanks=tanks)


if __name__ == "__main__":
    if len(sys.argv) > 1:  # a copy of the archive, where we have one already
        data = Path(sys.argv[1]).read_bytes()
    else:
        data = download(CONFIG["archive"])
    with zipfile.ZipFile(io.BytesIO(data)) as archive:
        out = {
            name: cut(archive, name, basin) for name, basin in CONFIG["fields"].items()
        }
    (HERE / "experts.json").write_text(json.dumps(out))
    for name, o in out.items():
        print(
            name,
            len(o["pictures"]),
            sum(len(p["pads"]) for p in o["pictures"]),
            len(o["found"]),
        )
