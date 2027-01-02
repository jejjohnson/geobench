"""The figures of tutorial 3.1, from the saved numbers. Nothing is computed here."""

from drawing import draw, fit
from fit_formula import CONFIG as FIT

from geobench.tutorials.digits import thin


FIGURES = {
    "mixing": "Carried and mixed, with one mixing",
    "arcs": "Five arcs of samplers",
    "shape": "Is it a bell?",
    "growth": "How the plume opens",
    "wall": "Does the gas add up?",
    "above": "One plume, for a nose and for a satellite",
}


if __name__ == "__main__":
    f = fit("formula")
    wall = f["wall"]
    draw(
        "plume_formula",
        "methane-plume-formula",
        FIGURES,
        dict(
            arcs=f["arcs"],
            shown=thin(f["shown"]),
            shape=thin(f["shape"]),
            widths=thin(f["widths"]),
            wall=dict(rows=thin(wall["rows"])),
            near=FIT["wall"]["near"],
            over=FIT["wall"]["over"],
        ),
    )
