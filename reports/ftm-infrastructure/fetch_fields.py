"""Nine oil and gas fields: a cut of a Sentinel-2 scene, and the outlines that the open
map has there, in `fields/`."""

import json
from pathlib import Path

import numpy as np
import shapely
from archives import outlines, squares
from pyproj import Transformer

from geobench.tutorials.settings import read_settings


HERE = Path(__file__).resolve().parent
CONFIG = read_settings(__file__)


def drawn(field):
    """The outlines in a field, in metres east and north of its south-west corner."""
    c, (x, y), wide = CONFIG, field["corner"], 1000 * field["side"]
    there = Transformer.from_crs(field["epsg"], 4326, always_xy=True)
    back = Transformer.from_crs(4326, field["epsg"], always_xy=True)
    lon, lat = there.transform([x, x + wide, x, x + wide], [y, y, y - wide, y - wide])
    box = min(lon), min(lat), max(lon), max(lat)
    square, kept = shapely.box(0, 0, wide, wide), []
    for kind in dict.fromkeys(k for k, *_ in c["kinds"]):
        names = {a: b for k, a, b in c["kinds"] if k == kind}
        for row in outlines(c["overture"], c["release"], kind, box).to_pylist():
            if row["class"] not in names:
                continue
            shape = shapely.transform(
                shapely.from_wkb(row["geometry"]),
                lambda p: np.stack(back.transform(p[:, 0], p[:, 1]), 1) - [x, y - wide],
            )
            if not shape.intersects(square):
                continue
            tags = dict(row["source_tags"] or [])
            kept.append(
                dict(
                    id=row["id"],
                    kind=names[row["class"]],
                    of=tags.get("industrial") or tags.get("content"),
                    edited=(row["sources"][0]["update_time"] or "")[:10],
                    source=row["sources"][0]["dataset"],
                    shape=shapely.to_wkt(shape, rounding_precision=1),
                )
            )
    return kept


if __name__ == "__main__":
    (HERE / "fields").mkdir(exist_ok=True)
    for name, field in CONFIG["fields"].items():
        scene = f"{CONFIG['scenes']}/{field['scene']}"
        picture = squares(
            scene, CONFIG["bands"], [field["corner"]], 100 * field["side"]
        )
        np.savez_compressed(HERE / f"fields/{name}.npz", light=picture[0])
        found = drawn(field)
        (HERE / f"fields/{name}.json").write_text(json.dumps(found))
        count = {k: sum(f["kind"] == k for f in found) for *_, k in CONFIG["kinds"]}
        print(name, picture.shape, int((picture == 0).sum()), count, flush=True)
