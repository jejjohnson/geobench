"""What Carbon Mapper's catalogue says of the picture of 35.1. Not a stage: `data.dvc`
holds what it wrote. `fit_scene.py` opens it after its own answer."""

import json
from pathlib import Path

from geobench.core.download import download
from geobench.tutorials.settings import read_settings


HERE = Path(__file__).resolve().parent
CONFIG = read_settings(__file__)


if __name__ == "__main__":
    box = "&".join(f"bbox={v}" for v in CONFIG["box"])
    got = json.loads(download(f"{CONFIG['plumes']}?{box}&limit={CONFIG['limit']}"))
    if got["bbox_count"] > CONFIG["limit"]:
        raise ValueError("the box holds more plumes than one page")
    rows = [
        dict(
            name=p["plume_id"],
            when=p["scene_timestamp"],
            at=p["geometry_json"]["coordinates"][::-1],
            rate=p["emission_auto"],
            error=p["emission_uncertainty_auto"],
            wind=p["wind_speed_avg_auto"],
            comes_from=p["wind_direction_avg_auto"],
        )
        for p in got["items"]
        if p["scene_timestamp"].startswith(CONFIG["minute"])
    ]
    (HERE / "data/catalogue.json").write_text(json.dumps(rows, indent=1) + "\n")
