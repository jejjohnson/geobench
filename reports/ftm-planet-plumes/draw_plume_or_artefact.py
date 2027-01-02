"""The figures of tutorial 34.2, from the saved numbers. Nothing is computed here."""

import numpy as np
from drawing import HERE, draw, fit, packed, tile

from geobench.tutorials.digits import thin


FIGURES = {
    "pair": "Look at what lies under the gas",
    "models": "Who can tell them apart?",
    "reasons": "Why does it say so?",
}


def over(x):
    """A field over its middle, in its own spreads, holes as the smallest number."""
    with np.errstate(over="ignore"):
        x = np.where(np.isfinite(x), x, np.nan)
    low, high = np.nanquantile(x, [0.1, 0.9])
    scaled = np.clip((x - np.nanmedian(x)) / max(high - low, 1e-6), -3, 3)
    return packed(np.where(np.isfinite(scaled), scaled, -9), 1000.0)


def box(patch):
    """The box around a patch: its top, left, height and width as shares of the tile."""
    row, column = np.nonzero(patch)
    top, left = row.min(), column.min()
    return [
        v / len(patch)
        for v in (top, left, row.max() + 1 - top, column.max() + 1 - left)
    ]


if __name__ == "__main__":
    f, j = fit("artefact"), fit("judged")
    d = np.load(HERE / "fits/judged.npz")
    shown = [
        dict(
            said=s["said"],
            why=s["why"],
            latitude=s["latitude"],
            longitude=s["longitude"],
            patch=box(d["shown_patch"][k]),
            maps=dict(
                gas=tile(d["shown_gas"][k]),
                misfit=over(d["shown_misfit"][k]),
                ground=over(d["shown_albedo"][k]),
            ),
        )
        for k, s in enumerate(j["shown"])
    ]
    draw(
        "plume_or_artefact",
        "methane-plume-or-artefact",
        FIGURES,
        thin(
            dict(scores=f["scores"], spread=f["spread"], eye=f["eye"], usual=j["usual"])
        )
        | dict(shown=shown),
    )
