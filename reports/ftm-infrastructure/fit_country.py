"""The numbers of 22.7: what a network finds in fields that it has never seen, with its
line from home, and what a few labels from the new field add."""

import json

import numpy as np
from fields import FETCH, HERE, Field
from fit_nets import CONFIG as NETS
from fit_where import CONFIG as WHERE, bright, found, part
from read_fields import CONFIG as READS, piece
from scores import at_line, best_line, curve, inside, matched

from geobench.tutorials.settings import read_settings


CONFIG = read_settings(__file__)


def place_of(name):
    """The ground that judges a network in a field."""
    return part("test") if name == "delaware" else piece(name)


def home_line(net):
    """The line that is best on practice ground at home. A network that has learned from
    a few blocks of a new field keeps the line of the one it started from, and one that
    began from nothing has no home: it gets the line of `CONFIG`."""
    recipe = NETS["nets"][net]
    if "delaware" not in recipe["fields"]:
        return home_line(recipe["start"]) if "start" in recipe else CONFIG["line"]
    boxes, scores = found(net)
    home, place = Field("delaware"), part("practice")
    here = inside(boxes, *place)
    return best_line(boxes[here], scores[here], home.boxes[inside(home.boxes, *place)])


def judged(pads, boxes, scores, line):
    """Average precision, the scores at a line, and the best F1 that any line gives."""
    hit = matched(boxes, pads) >= 0
    best = at_line(boxes, scores, pads, best_line(boxes, scores, pads))
    return dict(
        line=line,
        mean=curve(hit, len(pads))[2],
        best=best["f1"],
        **at_line(boxes, scores, pads, line),
    )


if __name__ == "__main__":
    fields = {name: Field(name) for name in FETCH["fields"]}
    home, out = json.loads((HERE / "fits/where.json").read_text()), {}
    lines = {net: home_line(net) for net in CONFIG["nets"]}
    for name, field in fields.items():
        place = place_of(name)
        pads = field.boxes[inside(field.boxes, *place)]
        rows = {}
        for net, line in lines.items():
            if name in READS["reads"][net]:
                boxes, scores = found(net, name)
                here = inside(boxes, *place)
                rows[net] = judged(pads, boxes[here], scores[here], line)
        boxes, scores = bright(
            field,
            place,
            *(home["settings"][k] for k in ("wide", "line")),
            WHERE["bright"]["least"],
        )
        rows["bright"] = judged(pads, boxes, scores, home["bright"]["line"])
        light = np.median(
            field.seen[:, slice(*place[::2]), slice(*place[1::2])].reshape(6, -1), 1
        )
        out[name] = dict(
            where=field.where,
            pads=len(pads),
            place=[int(v) for v in place],
            ground=light.tolist(),
            nets=rows,
        )
        print(
            name,
            len(pads),
            {
                k: [
                    round(v[q], 2)
                    for q in ("mean", "precision", "recall", "f1", "best")
                ]
                for k, v in rows.items()
            },
            flush=True,
        )
    (HERE / "fits/country.json").write_text(json.dumps(out))
