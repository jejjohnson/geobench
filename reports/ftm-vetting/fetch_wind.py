"""The wind that Planet publishes with each plume of three scenes: IFS, averaged around
the plume. Not a stage: it writes `wind.json`, which `wind.json.dvc` holds."""

import json
from pathlib import Path

from geobench.core.download import download
from geobench.tutorials.settings import read_settings


HERE = Path(__file__).resolve().parent
CONFIG = read_settings(__file__)
KEEP = ("wind_direction_avg", "wind_direction_std", "wind_speed_avg", "wind_speed_std")


def winds(name):
    """The plumes of a scene by their letter: where they start and the wind there."""
    text = download(f"{CONFIG['host']}/ql_ch4_json/{name}_ql_ch4_json.geojson")
    out = {}
    for one in json.loads(text)["features"]:
        about, (east, north) = one["properties"], one["geometry"]["coordinates"]
        out[about["plume_id"][-1]] = dict(
            east=east, north=north, **{k: about.get(k) for k in KEEP}
        )
    return out


if __name__ == "__main__":
    out = {name: winds(scene) for name, scene in CONFIG["scenes"].items()}
    (HERE / "wind.json").write_text(json.dumps(out, indent=1))
    print({k: len(v) for k, v in out.items()})
