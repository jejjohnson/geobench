"""The figures of tutorial 24.5, from the saved numbers. Nothing is computed here."""

import numpy as np
from drawing import draw, field, fit, gas
from fit_positive import CONFIG

from geobench.tutorials.digits import thin


FIGURES = {
    "map": "Six leaks among 182 sites",
    "total": "Too much, too little, or right",
    "once": "One step isn't enough",
    "steps": "Step after step",
    "guess": "What we think of a quiet site",
}
WAYS = {
    "widecut": ("bell curve, negatives set to zero", "f1"),
    "wide": ("bell curve", "f4"),
    "least": ("best fit without negatives", "f2"),
    "again": ("log-normal, solved in steps", "f3"),
}


if __name__ == "__main__":
    f = fit("positive")
    s, found = f["shown"], f["found"]
    middle = lambda g: float(np.median([g(o) for o in found]))
    totals = {k: [o[k]["total"] / o["true"] for o in found] for k in WAYS}
    path = [float(np.sum(p)) for p in s["path"]]
    top = max(*path, sum(s["true"]))
    step = next(v for v in (1000, 2000, 5000, 10000) if top / v < 6)
    draw(
        "positive",
        "methane-positive-rates",
        FIGURES,
        dict(
            field=field(),
            toward=CONFIG["wind"]["toward"],
            shown=dict(seen=gas(s["seen"]))
            | thin({k: s[k] for k in ("true", "wide", "again")}),
            totals=thin(
                [
                    dict(
                        words=w,
                        colour=c,
                        half=float(np.median(totals[k])),
                        likely=np.quantile(totals[k], [0.1, 0.9]).tolist(),
                    )
                    for k, (w, c) in WAYS.items()
                ]
            ),
            errors=[
                dict(words=w, colour=c, value=round(v), show=f"{round(v):,} kg/h")
                for k, (w, c) in WAYS.items()
                for v in [middle(lambda o, k=k: o[k]["leaks"])]
            ],
            ratios=thin(
                [
                    dict(
                        ratio=r["ratio"],
                        # far beyond the axis the exact number means nothing
                        once=min(
                            r["once"] / r["ratio"] / CONFIG["prior"]["middle"], 1e6
                        ),
                        again=r["again"] / r["ratio"] / CONFIG["prior"]["middle"],
                    )
                    for r in f["ratios"]
                ]
            ),
            path=dict(
                total=thin(path), top=top * 1.05, rows=list(range(0, int(top), step))
            ),
            guesses=thin(f["guesses"]),
            guessTop=21000,
        ),
    )
    print(totals["again"][:3], f["guesses"], path)
