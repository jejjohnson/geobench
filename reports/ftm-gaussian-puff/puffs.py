"""What the scripts of chapter 4 share: the settings, the widths of a puff, and the files."""

import json
import sys
from pathlib import Path


from geobench.tutorials.settings import read_settings


HERE = Path(__file__).resolve().parent
PLUME = HERE.parent / "ftm-gaussian-plume"
sys.path.append(str(PLUME))  # chapter 3: its simulated pictures and its satellite plumes

from grass import quantiles as quantiles, widths as widths

CONFIG = read_settings(__file__)
RATE, WIND = CONFIG["station"]["rate"] / 3600, CONFIG["station"]["wind"]


def save(name, values):
    (HERE / "fits").mkdir(exist_ok=True)
    text = json.dumps(values, default=lambda v: v.tolist(), allow_nan=False)
    (HERE / f"fits/{name}.json").write_text(text + "\n")
