"""The figures of tutorial 22.2, from the saved numbers. Nothing is computed here."""

from collections import Counter

from drawing import draw, fit, rings, settings, shot, thin
from fields import Field

from geobench.tutorials.settings import read_settings


FIGURES = {
    "outlines": "What the open map says, on the picture",
    "shift": "How far the outlines lie from the pads",
    "missing": "Pads that the open map doesn't have",
    "age": "When the outlines were last edited",
    "holes": "What is in an empty tile?",
    "worse": "What worse labels do to a detector",
}
CONFIG = read_settings(__file__)


def piece(name, top, left):
    """A piece of a field and its outlines."""
    field, n = Field(name), CONFIG["side"]
    return dict(
        shot=shot(field.light[:, top : top + n, left : left + n]),
        rings=rings(field.pads, (top, left, top + n, left + n)),
    )


def short(one):
    """What a figure needs of a detector's scores."""
    keys = ("mean", "line", "precision", "recall", "f1", "finds", "right")
    return {k: thin(one[k], 3) for k in keys}


if __name__ == "__main__":
    f, w = fit("maps"), fit("worse")
    fields = []
    for name, one in f["fields"].items():
        many = Counter(tuple(m) for m in one["moves"])
        fields.append(
            dict(
                name=name,
                where=one["where"],
                clear=one["clear"],
                far=thin(one["far"], 3),
                moves=[[*m, n] for m, n in sorted(many.items())],
                years=one["years"],
                experts=one.get("experts"),
            )
        )
    draw(
        "open_maps",
        "methane-open-maps",
        FIGURES,
        dict(
            spots={k: piece(*v) for k, v in CONFIG["spots"].items()},
            fields=fields,
            holes=dict(
                share=f["holes"]["share"],
                tiles=f["holes"]["tiles"],
                rows=[
                    {k: thin(v, 4) for k, v in r.items()} for r in f["holes"]["rows"]
                ],
            ),
            astray=settings("fit_maps")["astray"],
            line=settings("fit_worse")["line"],
            worse=[
                dict(
                    moved=v["moved"],
                    lost=v["lost"],
                    far=thin(v["far"], 3),
                    own=short(v["own"]),
                    fixed=short(v["fixed"]),
                )
                for v in w.values()
            ],
        ),
    )
