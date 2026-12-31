"""The figures of tutorial 16.3, from the saved fits. Nothing is fitted here.

pixi run dvc repro reports/xev-central-italy/dvc.yaml:draw_branching
"""

import json

import numpy as np
from figures import draw, packed
from posterior import CONFIG as KEPT
from quakes import HERE, quakes

from geobench.tutorials.figures import rounded
from geobench.tutorials.settings import read_settings


CONFIG = read_settings(__file__)
FIGURES = {
    "prior": "What we think before, and after",
    "family": "From children to families",
    "growing": "The branching ratio, day after day",
    "week": "The next seven days, fitted again each morning",
    "smallest": "The answer depends on the smallest quake that counts",
}


def triples(rows):
    """Medians and ranges as three lists."""
    middle, low, high = np.array(rows).T
    return dict(middle=middle, low=low, high=high)


def lists(columns, digits):
    return {k: rounded(v, digits) for k, v in columns.items()}


if __name__ == "__main__":
    fit = json.loads((HERE / "fits/branching.json").read_text())
    times, days = quakes(), fit["days"]
    edges = np.linspace(0, CONFIG["most"], CONFIG["bars"] + 1)
    priors = {}
    for row in fit["priors"]:
        if row["kernel"] != "exponential":
            continue
        # above the last bar there's nothing to see
        bars = np.histogram(row["draws"][1], edges)[0] / len(row["draws"][1])
        priors.setdefault(row["prior"], {})[row["end"]] = dict(
            quakes=int((times < row["end"]).sum()),
            children=rounded(row["numbers"][1], 3),
            above=row["above"],
            family=row["family"] and rounded(row["family"], 2),
            bars=rounded(bars / np.diff(edges), 2),
        )
    sizes = {}
    for row in fit["magnitudes"]:
        kept = dict(magnitude=row["magnitude"], quakes=row["events"])
        kept[row["kernel"]] = rounded(row["year"], 3)
        sizes.setdefault(row["magnitude"], {}).update(kept)
    draw(
        "branching",
        "xev_branching.md",
        "central-italy-branching",
        FIGURES,
        dict(
            times=packed(times),
            priors=priors,
            daily=dict(
                first=days["power"][0]["end"],
                came=[r["came"] for r in days["power"]],
                **{
                    kernel: dict(
                        **lists(triples([r["year"] for r in rows]), 3),
                        **{
                            how: lists(triples([r["next"][how] for r in rows]), 0)
                            for how in ("draws", "best")
                        },
                    )
                    for kernel, rows in days.items()
                },
            ),
            most=CONFIG["most"],
            laws={k: list(v.values())[0] for k, v in KEPT["children"].items()},
            magnitudes=[sizes[m] for m in sorted(sizes)],
        ),
    )
