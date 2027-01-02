"""The figures of tutorial 35.5, from the saved numbers. Nothing is computed here."""

import numpy as np
from figuring import draw, fit, packed, thin


FIGURES = {
    "answer": "Our answer, before the meter",
    "bars": "Do the bars hold the meter?",
    "coverage": "Promised and held",
    "passes": "Our own chain over the meter",
}


def shown():
    a, d = fit("answer"), fit("meter")
    one = a["answers"][0]
    passes = []
    for p in d["passes"]:
        signal = packed(np.array(p.pop("signal")), 100.0)
        passes.append(thin(p, 4) | dict(signal=signal))
    keep = (
        "count",
        "passes",
        "holds",
        "range",
        "stretch",
        "stretch_range",
        "middle",
        "spread",
        "claimed",
    )
    teams = {
        k: thin({n: v[n] for n in keep}, 3) | dict(rows=v["rows"])
        for k, v in d["teams"].items()
        if k.endswith(("_1", "_2"))
    }
    return dict(
        answer=dict(
            gas=packed(np.array(one["gas"]), 1.0),
            light=packed(np.array(one["light"]), 1.0),
            mask="".join(str(v) for row in one["mask"] for v in row),
            parts=thin(one["parts"], 3),
            bar=thin(one["answer"], 4),
            alone=thin({k: v["log"] for k, v in one["budget"]["alone"].items()}, 3),
            mass=round(one["mass"], 1),
            length=round(one["length"]),
            wind=thin(one["wind"]["wind"], 3),
        ),
        teams=teams,
        learned=thin(d["teams"]["learned"], 3),
        passes=passes,
        levels=d["levels"],
    )


if __name__ == "__main__":
    draw("blind_test", "methane-blind-test", FIGURES, shown())
