"""The figures of tutorial 20.4, from the saved numbers. Nothing is computed here."""

import json

from drawing import REPORTS, draw, fit, reading

from geobench.tutorials.digits import thin


FIGURES = {
    "switches": "Turn the wells on and off",
    "belief": "How many leaks does it believe in?",
    "alone": "One leak, and how many it finds",
    "found": "How often the second leak is found",
    "size": "How large is the second leak?",
}


ROWS = slice(5, 37)  # of cells: what the maps show


def lines():
    """What the lines of 19.5 say of pairs like ours, by the size of the second leak."""
    cut = json.loads((REPORTS / "ftm-mass-balance/fits/cut.json").read_text())
    return {str(s["ratio"]): thin(s["of"]) for s in cut["seconds"]}


if __name__ == "__main__":
    f = fit("two")
    drop = ("gains", "extra", "sizes", "firsts")
    of = lambda kind: dict(
        limit=thin(f[kind]["limit"]),
        of=[thin({k: v for k, v in o.items() if k not in drop}) for o in f[kind]["of"]],
    )
    draw(
        "two_leaks",
        "methane-two-leaks",
        FIGURES,
        dict(
            {k: f[k] for k in ("names", "sites", "switches", "chance", "rate")},
            size=f["size"],
            source=thin([f["source"][0] - ROWS.start, f["source"][1]]),
            wrongly=f["wrongly"],
            shown=[
                dict(
                    ratio=s["ratio"],
                    reading=reading(s["reading"][ROWS]),
                    made=[reading(m[ROWS]) for m in s["made"]],
                    of=thin(s["of"]),
                )
                for s in f["shown"]
            ],
            white=of("white"),
            clumps=of("clumps"),
            lines=lines(),
        ),
    )
