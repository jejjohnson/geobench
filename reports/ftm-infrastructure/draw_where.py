"""The figures of tutorial 22.4, from the saved numbers. Nothing is computed here."""

import json
from collections import Counter

from drawing import HERE, draw, fit, np, rings, settings, shot, thin
from fields import Field
from fit_where import found
from scores import inside

from geobench.tutorials.settings import read_settings


FIGURES = {
    "hills": "A small hill on every site",
    "finds": "What the network finds",
    "overlap": "When is a box right?",
    "curve": "Right finds against found pads",
    "sizes": "Large pads are easier",
    "looked": "We looked at its mistakes",
}
CONFIG = read_settings(__file__)
EYE = ("finds", "misses")


def piece(field, top, left):
    """A piece of the test ground, its outlines, and the finds of a network there."""
    n, (boxes, scores) = CONFIG["side"], found(CONFIG["net"])
    near = inside(boxes, top, left, top + n, left + n)
    near &= scores >= CONFIG["least"]
    return dict(
        shot=shot(field.light[:, top : top + n, left : left + n]),
        rings=rings(
            field.pads[inside(field.boxes, top, left, top + n, left + n)],
            (top, left, top + n, left + n),
        ),
        finds=[
            [
                *(thin(float(v), 4) for v in b - [top, left, top, left]),
                round(float(s), 2),
            ]
            for b, s in zip(boxes[near], scores[near], strict=True)
        ],
    )


def example(field, box):
    """One of the mistakes that we looked at."""
    half = CONFIG["half"]
    corner = [
        int(np.clip((a + b) / 2 - half, 0, field.side - 2 * half))
        for a, b in (box[::2], box[1::2])
    ]
    top, left = corner
    return dict(
        shot=shot(field.light[:, top : top + 2 * half, left : left + 2 * half]),
        box=(np.array(box) - [*corner, *corner]).round(1).tolist(),
    )


if __name__ == "__main__":
    f, field = fit("where"), Field("delaware")
    looked = json.loads((HERE / "looked.json").read_text())
    listed = found(CONFIG["net"])[0]
    for one in looked["finds"]:  # judged by eye: they belong to this very network
        if not (np.abs(listed - one["box"]).max(1) < 0.1).any():
            raise ValueError(
                f"{one['box']} is not a find of {CONFIG['net']}: look again"
            )
    nets = [k for k in f if k.startswith("field")]
    thinned = lambda c: {k: [thin(v, 3) for v in x] for k, x in c.items()}
    draw(
        "where",
        "methane-where",
        FIGURES,
        dict(
            pieces=[piece(field, *at) for at in CONFIG["pieces"]],
            hill=settings("finder")["hill"],
            least=CONFIG["least"],
            overlap=settings("scores")["overlap"],
            line=thin(f[CONFIG["net"]]["line"], 2),
            lists={
                k: dict(
                    curve=thinned(f[k]["curve"]),
                    **{
                        q: thin(f[k][q], 3)
                        for q in ("mean", "precision", "recall", "f1", "line")
                    },
                    pads=f[k]["pads"],
                    finds=f[k]["finds"],
                    right=f[k]["right"],
                    overlaps=[thin(v, 3) for v in f[k]["overlaps"]],
                    sizes=f[k]["sizes"],
                )
                for k in [*nets, "bright"]
            },
            overlaps=settings("fit_where")["overlaps"],
            sides=settings("fit_where")["sides"],
            looked={
                k: dict(
                    counts=Counter(r["we"] for r in looked[k]),
                    shown={
                        w: example(field, looked[k][i]["box"])
                        for w, i in CONFIG["examples"][k].items()
                    },
                )
                for k in EYE
            },
        ),
    )
