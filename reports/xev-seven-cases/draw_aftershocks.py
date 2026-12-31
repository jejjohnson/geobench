"""The figures of tutorial 24.5, from the saved fits. Nothing is fitted here."""

import numpy as np
from cases import HERE, read
from panels import REPORTS, draw, thin

from geobench.tutorials.settings import read_settings


CONFIG = read_settings(HERE / "aftershocks.py")
SHOCKS = CONFIG["shocks"]
START = read_settings(REPORTS / "xev-central-italy/quakes.py")["start"]
WAYS = ("free", "neither", "alone", "borrowed", "both", "blind", "year")
WAYS_MADE = ("free", "neither", "alone", "both", "law")
FIGURES = {
    "record": "The first ten days after each shock",
    "borrow": "What the published law says",
    "missed": "Quakes that nobody saw",
    "told": "Told and came",
    "daily": "The chance of a strong one, day by day",
    "made": "A hundred made sequences",
}


if __name__ == "__main__":
    fit, checks = read("aftershocks"), read("aftershock_checks")
    law = {(r["shock"], r["hours"]): r["law"] for r in read("law")["moments"]}
    with np.load(HERE / "fits/aftershocks.npz") as f:
        time, size = f["time"], f["size"]
    first = {n: next(r for r in fit["moments"] if r["shock"] == n) for n in SHOCKS}
    after = {}
    for name, row in first.items():
        hours = (time - row["day"]) * 24 + row["hours"]
        keep = (hours > -1e-3) & (hours < 240)
        after[name] = [thin(hours[keep], 4), np.round(size[keep], 1).tolist()]
    draw(
        "aftershock_forecast",
        "central-italy-first-hours",
        FIGURES,
        dict(
            shocks=SHOCKS,
            after=after,
            missed=CONFIG["missed"]
            | dict(seen=fit["year"]["seen"][0], smallest=CONFIG["smallest"]),
            larger=thin(fit["larger"], 3),
            missing=thin(fit["missing"], 4),
            most=CONFIG["most_counted"],
            start=str(START),
            moments=thin(
                [
                    {k: r[k] for k in ("shock", "hours", "read", "came", "largest")}
                    | {w: r[w]["range"] + r[w]["strong"] for w in WAYS}
                    | {"law": (q["range"] + q["strong"]) if (q := law.get((r["shock"], r["hours"]))) else None}
                    for r in fit["moments"]
                ]
            ),
            daily=thin([[r["day"], *r["both"]["strong"]] for r in fit["daily"]], 3),
            strong=[
                [round(float(t), 3), round(float(s), 1)]
                for t, s in zip(time, size, strict=True)
                if s >= 5 and t < fit["daily"][-1]["day"] + 1
            ],
            below={
                w: np.histogram([r[w]["below"] for r in checks["made"]], np.linspace(0, 1, 11))[0].tolist()
                for w in WAYS_MADE
            },
        ),
    )
