"""A film of one metered leak, the wind beside it, and a spring of wind by the minute.

Not a stage: it reads three pictures of AVIRIS-3 and the wind of that morning (Thompson,
Eastwood and others 2025, Zenodo, CC BY 4.0 and Apache 2.0), and the wind at Colorado's test
site METEC (FastGaussianPuff, MIT). It writes `data/film.npz` and `data/winds.npz`, which
`data.dvc` holds."""

import csv
import re
import urllib.request
import zipfile
from datetime import datetime
from hashlib import md5
from pathlib import Path
from xml.etree import ElementTree

import numpy as np

from geobench.tutorials.settings import read_settings


HERE = Path(__file__).resolve().parent
CONFIG = read_settings(__file__)
# the bands of AVIRIS-3's geometry file that are read
AZIMUTH, ZENITH, HOUR = 1, 2, 9
SHEET = "{http://schemas.openxmlformats.org/spreadsheetml/2006/main}"


def file(url, md5sum):
    """One file, read once and kept in `raw/`."""
    path = HERE / "raw" / md5sum
    if not path.exists():
        path.parent.mkdir(exist_ok=True)
        with urllib.request.urlopen(url, timeout=900) as got:
            path.write_bytes(got.read())
    if md5(path.read_bytes()).hexdigest() != md5sum:
        raise ValueError(f"{url} isn't the file that we used")
    return path


def picture(film, frame, kind, dtype):
    """One picture as (row, band, column), and the corner of its first pixel   [m]."""
    name = next(n for n in film.namelist() if frame in n and n.endswith(kind + ".hdr"))
    head = film.read(name).decode()
    size = lambda word: int(re.search(rf"{word}\s*= (\d+)", head)[1])
    place = re.search(r"UTM, 1, 1, ([\d.]+), ([\d.]+), ([\d.]+)", head)
    values = np.frombuffer(film.read(name.removesuffix(".hdr")), dtype)
    shape = size("lines"), size("bands"), size("samples")
    return values.reshape(shape), *(float(v) for v in place.groups())


def cut(film, frame):
    """The gas   [ppm m] in cells around the plume, when each row of cells was seen   [s],
    and how far a metre of height moves a thing on the ground   [m, east and north]."""
    gas, west, north, size = picture(film, frame, "CH4_ort", "<f4")
    look, *_ = picture(film, frame, "OBS_ort", "<f8")
    box, (east0, north0) = CONFIG["box"], CONFIG["source"]
    rows, columns = box["cells"]
    i, j = np.nonzero(gas[:, 0] > -9000)
    x = west + size * (j + 0.5) - east0 - box["west"]
    y = north - size * (i + 0.5) - north0 - box["south"]
    c, r = (x // box["size"]).astype(int), (y // box["size"]).astype(int)
    here = (c >= 0) & (c < columns) & (r >= 0) & (r < rows)
    i, j, at = i[here], j[here], r[here] * columns + c[here]
    count = np.bincount(at, minlength=rows * columns)

    def mean(v):
        with np.errstate(invalid="ignore"):
            return (np.bincount(at, v, rows * columns) / count).reshape(rows, columns)

    far, turn = np.tan(np.radians(look[i, ZENITH, j])), np.radians(look[i, AZIMUTH, j])
    lean = [-mean(far * np.sin(turn)), -mean(far * np.cos(turn))]
    return mean(gas[i, 0, j]), 3600 * mean(look[i, HOUR, j]), np.array(lean)


def table(path):
    """The columns of a small Excel file by their titles, as numbers; an empty cell is NaN."""
    with zipfile.ZipFile(path) as book:
        shared = ElementTree.fromstring(book.read("xl/sharedStrings.xml"))
        words = ["".join(t.text or "" for t in s.iter(SHEET + "t")) for s in shared]
        sheet = ElementTree.fromstring(book.read("xl/worksheets/sheet1.xml"))
    rows = []
    for row in sheet.iter(SHEET + "row"):
        cells = {re.match("[A-Z]+", c.get("r"))[0]: c for c in row.iter(SHEET + "c")}
        rows.append({k: c.findtext(SHEET + "v") for k, c in cells.items()})
    title = {k: words[int(v)].strip() for k, v in rows[0].items()}
    return {
        name: np.array([float(r.get(k) or "nan") for r in rows[1:]]) for k, name in title.items()
    }


if __name__ == "__main__":
    (HERE / "data").mkdir(exist_ok=True)
    with zipfile.ZipFile(file(**CONFIG["film"])) as film:
        parts = [cut(film, frame) for frame in CONFIG["frames"]]
    gas, seen, lean = (np.array(p, "f4") for p in zip(*parts, strict=True))
    wind = table(file(**CONFIG["wind"]))
    there = np.isfinite(wind["UTC Time"])
    column = lambda name: wind[name][there]
    np.savez_compressed(
        HERE / "data/film.npz",
        gas=gas,
        seen=seen,
        lean=lean,
        when=np.rint(column("UTC Time") * 86400),
        high=column("10m wind"),
        low=column("2m wind"),
        meter=column("Metered flux"),
        lidar=np.array([column(f"LIDAR {z}m") for z in CONFIG["lidar"]]),
        era5=column("ERA5 10m")[0],
        hrrr=column("HRRR 10m")[0],
    )
    site = CONFIG["site"]
    raw = site["repository"].replace("github.com", "raw.githubusercontent.com")
    path = file(f"{raw}/{site['commit']}/{site['file']}", site["md5sum"])
    with path.open() as text:
        rows = list(csv.DictReader(text))
    when = [datetime.fromisoformat(r["timestamp"]).timestamp() for r in rows]
    np.savez_compressed(
        HERE / "data/winds.npz",
        when=np.array(when),
        speed=np.array([r["wind_speed"] for r in rows], "f4"),
        # degrees; where zero is doesn't matter here, only how far the wind turns
        way=np.array([r["wind_dir"] for r in rows], "f4") % 360,
    )
    print(gas.shape, seen[:, 40, 70], lean[:, :, 40, 70], column("10m wind")[:3])
