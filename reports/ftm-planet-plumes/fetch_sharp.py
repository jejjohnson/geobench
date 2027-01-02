"""What sharp satellites and planes saw, from the open catalogue of Carbon Mapper: every
plume of methane, and every look of Tanager-1 and EMIT, with or without a plume. Not a
stage: the catalogue grows every day, so DVC holds `data/sharp.npz`."""

import csv
import json
import urllib.parse

import numpy as np
from orbits import HERE

from geobench.core.download import download
from geobench.tutorials.settings import read_settings


CONFIG = read_settings(__file__)
RAW = HERE / "raw/sharp"


def plumes():
    """The rows of the catalogue's table, page by page."""
    path = RAW / "plumes.csv"
    if not path.exists():
        pages, first = [], 0
        while True:
            ask = dict(limit=CONFIG["page"], offset=first, plume_gas="CH4")
            url = CONFIG["plumes"] + "?" + urllib.parse.urlencode(ask)
            lines = download(url).decode().splitlines()
            pages += lines if not pages else lines[1:]
            first += CONFIG["page"]
            if len(lines) <= CONFIG["page"]:
                break
        path.write_text("\n".join(pages) + "\n")
    with path.open() as f:
        return list(csv.DictReader(f))


def looks(name):
    """Every scene of one instrument."""
    path = RAW / f"scenes_{name}.json"
    if not path.exists():
        scenes, size = [], CONFIG["scenes_page"]
        while True:
            ask = dict(limit=size, offset=len(scenes), instruments=name)
            url = CONFIG["scenes"] + "?" + urllib.parse.urlencode(ask)
            part = json.loads(download(url))["items"]
            scenes += part
            if len(part) < size:
                break
        path.write_text(json.dumps(scenes))
    return json.loads(path.read_text())


def number(words):
    return float(words) if words else np.nan


if __name__ == "__main__":
    RAW.mkdir(parents=True, exist_ok=True)
    rows = plumes()
    scene_of = [r["plume_id"].rsplit("-", 1)[0] for r in rows]
    scenes = [s | dict(of=k) for k, n in enumerate(CONFIG["looks"]) for s in looks(n)]
    where = {s["name"]: k for k, s in enumerate(scenes)}
    day = lambda words: np.array([w[:19] for w in words], "datetime64[s]")
    np.savez_compressed(
        HERE / "data/sharp.npz",
        instrument=np.array([r["instrument"].lower() for r in rows]),
        latitude=np.array([number(r["plume_latitude"]) for r in rows], "f4"),
        longitude=np.array([number(r["plume_longitude"]) for r in rows], "f4"),
        # t/h; a plume without a rate is not a number
        rate=np.array([number(r["emission_auto"]) for r in rows], "f4") / 1000,
        doubt=np.array([number(r["emission_uncertainty_auto"]) for r in rows], "f4")
        / 1000,
        sector=np.array([r["ipcc_sector"] for r in rows]),
        time=day([r["datetime"] for r in rows]),
        look=np.array([where.get(s, -1) for s in scene_of]),
        look_of=np.array([s["of"] for s in scenes], "u1"),
        look_time=day([s["timestamp"] for s in scenes]),
        look_bounds=np.array([s["bounds"] for s in scenes], "f4"),
        look_clear=np.array([s["not_cloudy"] is True for s in scenes]),
    )
    print(len(rows), "plumes,", len(scenes), "looks")
