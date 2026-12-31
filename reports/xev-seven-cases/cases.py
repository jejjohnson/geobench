"""What the pages of chapter 24 share: ranges, and where the files lie."""

import json
from pathlib import Path

import numpy as np

from geobench.tutorials.settings import read_settings


HERE = Path(__file__).resolve().parent
CONFIG = read_settings(__file__)
ENDS = CONFIG["range"]  # the middle, then the two ends


def three(values, axis=0):
    """The median and the two ends of the 90 % range."""
    return np.quantile(np.asarray(values, float), ENDS, axis=axis).T.tolist()


def save(name, **numbers):
    """The numbers of a page, as `fits/<name>.json`."""
    (HERE / "fits").mkdir(exist_ok=True)
    text = json.dumps(numbers, indent=1, allow_nan=False)
    (HERE / f"fits/{name}.json").write_text(text + "\n")


def read(name):
    return json.loads((HERE / f"fits/{name}.json").read_text())
