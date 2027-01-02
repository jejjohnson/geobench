"""The gas, the wind and the temperature of Project Prairie Grass, in one file.

Not a stage: it clones a transcription of the two printed volumes and writes `data/grass.npz`,
which `data.dvc` holds."""

import csv
import subprocess
import tempfile
from pathlib import Path

import numpy as np

from geobench.tutorials.settings import read_settings


HERE = Path(__file__).resolve().parent
CONFIG = read_settings(__file__)


def rows(folder, name):
    with open(folder / name, newline="") as file:
        return list(csv.DictReader(file))


def number(row, name="value"):
    """A printed number, 0 where the page is blank because nothing was measured, and NaN
    where it says that the reading is lost."""
    if row["status"] == "not_measurable":
        return 0.0
    return float(row[name]) if row["status"] == "value" else np.nan


def read(folder):
    one, two = folder / "output/volume1/dataset", folder / "output/volume2/dataset"
    strength = rows(one, "source_strength.csv")
    runs = [r["run"] for r in strength]
    place = {r: k for k, r in enumerate(runs)}
    arcs, heights = CONFIG["arcs"], CONFIG["tower_heights"]
    levels = CONFIG["mast_heights"]
    many = len(runs)
    out = dict(
        runs=np.array(runs),
        rate=np.array([number(r) for r in strength]),  # g/s
        gas=np.full((many, len(arcs), 181), np.nan),  # mg/m3 at 1.5 m
        towers=np.full((many, 6, len(heights)), np.nan),  # mg/m3
        kept=np.full((many, len(arcs)), np.nan),
        wind=np.full((many, len(levels)), np.nan),  # m/s
        temperature=np.full((many, len(levels)), np.nan),  # degrees C
        vane=np.full((many, 2, 3), np.nan),
        when=np.full(many, "", dtype="U16"),
    )
    for r in rows(one, "arcs.csv"):
        at = (place[r["run"]], arcs.index(int(r["arc_m"])), int(r["post"]) - 1)
        out["gas"][at] = number(r, "concentration_mg_m3")
    for r in rows(one, "towers.csv"):
        at = (place[r["run"]], int(r["tower"]) - 1, heights.index(float(r["height_m"])))
        out["towers"][at] = number(r, "concentration_mg_m3")
    for r in rows(one, "evaporation_correction.csv"):
        if r["run"] in place:  # 63 and 64 were let go and never printed
            out["kept"][place[r["run"]], arcs.index(int(r["arc_m"]))] = number(r)
    kinds = ["wind_speed", "wind_direction", "sigma_theta"]
    for r in rows(one, "slow_response_wind.csv"):
        k = place.get(r["release"])
        if k is None:
            continue
        if r["quantity"] == "key:time_cst":
            out["when"][k] = f"{r['date']}T{r['token'][:-2].zfill(2)}:{r['token'][-2:]}"
        elif r["location"] == "source":
            at = ["10", "20"].index(r["period_min"]), kinds.index(r["quantity"])
            out["vane"][(k, *at)] = number(r)
    for r in rows(two, "table_8.1.csv"):
        if r["section"] in ("wind_speed", "temperature") and r["release"] in place:
            z = float(r["height_m"] or "nan")
            if z in levels:
                name = "wind" if r["section"] == "wind_speed" else "temperature"
                at = place[r["release"]], levels.index(z)
                # run 48S is printed twice: the first is the one at its time
                if np.isnan(out[name][at]):
                    scale = 0.01 if name == "wind" else 1.0  # printed in cm/s
                    out[name][at] = scale * number(r)
    return out


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as folder:
        git = lambda *words: subprocess.run(["git", "-C", folder, *words], check=True)
        git("init", "-q")
        git("fetch", "-q", "--depth", "1", CONFIG["from"], CONFIG["commit"])
        git("checkout", "-q", "FETCH_HEAD")
        out = read(Path(folder))
    (HERE / "data").mkdir(exist_ok=True)
    np.savez_compressed(HERE / "data/grass.npz", **out)
    for name, v in out.items():
        print(name, v.shape, v.dtype)
