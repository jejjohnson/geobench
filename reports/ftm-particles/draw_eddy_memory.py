"""The figures of tutorial 5.1, from the saved numbers. Nothing is computed here."""

from drawing import draw, fit
from fit_memory import CONFIG as MEMORY

from geobench.tutorials.digits import thin


FIGURES = {
    "paths": "Twelve particles",
    "early": "Early and late",
    "vane": "How long does a real gust last?",
    "judged": "Which rule knows the width?",
}


if __name__ == "__main__":
    f = fit("memory")
    groups = {
        name: dict(
            count=g["count"],
            share=g["share"]["middle"],
            likely=g["share"]["likely"],
            metres=g["memory"]["metres"],
            range=g["range"]["metres"],
            walk=g["walk"],
            factor=g["factor"],
            spread=g["likely"],
        )
        for name, g in f["groups"].items()
        if name != "calm"
    }
    example = dict(size=MEMORY["steps"]["size"], memory=MEMORY["steps"]["memory"])
    draw(
        "eddy_memory",
        "methane-eddy-memory",
        FIGURES,
        thin(dict(arcs=f["arcs"], groups=groups, example=example)),
    )
