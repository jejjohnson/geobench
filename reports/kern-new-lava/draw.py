"""The figures of the page on unusual changes.

    pixi run dvc repro reports/kern-new-lava/dvc.yaml:draw

`../kern-gulf-stream/module.py` writes `html/<figure>.html` and `html/change.mjs`.
"""

import base64
import io
import json
import sys

import numpy as np
from change import HERE, island
from PIL import Image


sys.path.insert(1, str(HERE.parent / "kern-gulf-stream"))
from module import pack, write  # noqa: E402


FIGURES = {
    "views": "La Palma before and after",
    "pairs": "Ordinary values, unusual pairs",
    "found": "Changes found by each score",
    "flagged": "What each score flags",
}


def picture(image):
    """Short infrared, infrared and red as red, green and blue, in base64."""
    seen = np.clip(image[..., [4, 2, 1]] ** 2 / 0.45, 0, 1) ** 0.7
    out = io.BytesIO()
    Image.fromarray((255 * seen).astype(np.uint8)).save(out, "JPEG", quality=82)
    return base64.b64encode(out.getvalue()).decode()


def four(levels):
    """Whole numbers from 0 to 3, four in a byte."""
    v = np.r_[levels, np.zeros(-len(levels) % 4, int)].reshape(-1, 4)
    return pack(v @ [1, 4, 16, 64], np.uint8)


if __name__ == "__main__":
    said = json.loads((HERE / "fits/change.json").read_text())
    before, after, land, lava = island()
    share = lambda draws: {
        k: [np.round(d["found"][k][1:], 4).tolist() for d in draws]
        for k in draws[0]["found"]
    }
    data = dict(
        shape=land.shape, before=picture(before), after=picture(after), land=four(land.ravel().astype(int)), lava=four(lava.ravel().astype(int)),
        levels={k: four(v) for k, v in said["shown"]["levels"].items()}, pairs={k: pack(v, scale=1e4) for k, v in said["shown"]["pairs"].items()},
        planted=share(said["planted"]), found={k: share(v) for k, v in said["lava"].items()},
    )  # fmt: skip
    write(HERE, "change", FIGURES, data)
