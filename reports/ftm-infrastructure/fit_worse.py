"""The second half of 22.2: what networks are worth that learned from worse outlines.
All are judged on the same test ground with the map as it is."""

import json

from fields import HERE, Field
from fit_nets import CONFIG as NETS
from fit_where import found, judged, misses

from geobench.tutorials.settings import read_settings


CONFIG = read_settings(__file__)


if __name__ == "__main__":
    field, out = Field("delaware"), {}
    for name in CONFIG["nets"]:
        boxes, scores = found(name)
        own = judged(field, boxes, scores)
        fixed = judged(field, boxes, scores, CONFIG["line"])
        recipe = NETS["nets"][name]
        out[name] = dict(
            moved=recipe.get("moved", 0),
            lost=recipe.get("lost", 0),
            own={k: v for k, v in own.items() if k != "curve"},
            fixed={k: v for k, v in fixed.items() if k != "curve"},
            **misses(field, boxes, scores, own["line"]),
        )
        print(name, out[name])
    (HERE / "fits/worse.json").write_text(json.dumps(out))
