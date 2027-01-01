"""The figures of tutorial 22.7, from the saved numbers. Nothing is computed here."""

import json
from collections import Counter

from drawing import HERE, draw, example, fit, np, rings, settings, shot, thin
from fetch_fields import CONFIG as FETCH
from fields import Field
from fit_where import found

from geobench.tutorials.settings import read_settings


FIGURES = {
    "abroad": "The same network in nine places",
    "transfer": "What it is worth away from home",
    "lines": "The line from home, and the best line",
    "few": "A few labels from the new field",
    "split": "Tested on tiles, tested on fields",
    "looked": "We looked at what the map calls wrong",
}
CONFIG = read_settings(__file__)
NETS = settings("fit_country")["nets"]
SHORT = ("line", "mean", "best", "precision", "recall", "f1", "finds", "right", "pads")


def piece(name, top, left):
    """A piece of a field, the map's outlines, and what two networks find in it above
    their line from home."""
    n, field = CONFIG["side"], Field(name)
    out = dict(
        shot=shot(field.light[:, top : top + n, left : left + n]),
        rings=rings(field.pads, (top, left, top + n, left + n)),
    )
    for net in CONFIG["nets"]:
        rows = fit("country")[name]["nets"]
        if net not in rows:
            continue
        boxes, scores = found(net, name)
        middle = (boxes[:, :2] + boxes[:, 2:]) / 2 - [top, left]
        here = ((middle > 0) & (middle < n)).all(1) & (scores >= rows[net]["line"])
        out[net] = np.round(boxes[here] - [top, left, top, left], 1).tolist()
    return out


def judged(name, seen):
    """What we said about a field's finds that the map doesn't have, and a picture of the
    first one of each kind."""
    field, first = Field(name), {}
    for one in seen:
        first.setdefault(one["we"], one["box"])
    return dict(
        counts=Counter(one["we"] for one in seen),
        shown={w: example(field, box, CONFIG["half"]) for w, box in first.items()},
    )


if __name__ == "__main__":
    looked = json.loads((HERE / "looked.json").read_text())["abroad"]
    f, r = fit("country"), fit("regions")
    fields = [
        dict(
            name=name,
            where=one["where"],
            pads=one["pads"],
            ground=thin(one["ground"], 2),
            nets={k: {q: thin(v[q], 3) for q in SHORT} for k, v in one["nets"].items()},
            **piece(name, *CONFIG["pieces"][name]),
        )
        for name, one in f.items()
    ]
    draw(
        "new_country",
        "methane-new-country",
        FIGURES,
        dict(
            fields=fields,
            net=CONFIG["nets"],
            nets=NETS,
            home=FETCH["fields"]["delaware"]["where"],
            split={
                k: {q: thin(v, 3) for q, v in r[k].items()}
                for k in ("share", "guess", "tiles", "fields")
            },
            many=r["many"],
            looked={name: judged(name, seen) for name, seen in looked.items()},
        ),
    )
