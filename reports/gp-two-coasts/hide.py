"""Hide readings on 20 June nights of the even years, and predict them from the rest of the night.

    pixi run python reports/gp-two-coasts/hide.py

Three kinds of holes, each filled by every model with the settings of `fit.py`:

- `strip`: 200 km along the peninsula, on one side, out to 100 km from its coast;
- `cloud`: 400 km along the peninsula, on one side, out to 300 km, as under a real field of clouds;
- `open`: squares of 200 km whose middle is more than 200 km from the peninsula.

In the first two only the nodes up to 100 km from the coast are scored, and a hole counts if at least `FEWEST` readings
in it are scored. Writes `fits/hidden.csv`, a row per hole and model, and `fits/hidden.json`, the errors over all
readings, the share inside two error bars (of a reading, so the noise is in the bar), and how often one model is better
than another: the difference of the squared errors per night, with its standard error over the nights.
"""

import json
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

import fit
import model
from geobench.tutorials.settings import read_settings


CONFIG = read_settings(__file__)


FEWEST = CONFIG["fewest"]
STRIP, CLOUD, SQUARE = (
    CONFIG["strip"],
    CONFIG["cloud"],
    CONFIG["square"],
)  # km along and km out, km


def holes(sea, side, away, down):
    """Every hole, as its kind, its number, the nodes that are hidden and those that are scored."""
    for kind, (length, out) in (("strip", STRIP), ("cloud", CLOUD)):
        for k in range(
            int(down.max() // length)
        ):  # whole lengths only: the mouth of the Gulf is no coast
            for gulf in (0, 1):
                hidden = (side == gulf) & (away < out) & (down // length == k)
                yield kind, 2 * k + gulf, hidden, hidden & (away < model.NEAR)
    square = (sea.xy // SQUARE).astype(int)
    middle = (square + 0.5) * SQUARE
    for k, one in enumerate(np.unique(square, axis=0)):
        hidden = (square == one).all(1)
        if away[np.hypot(*(sea.xy - middle[hidden][0]).T).argmin()] > 200:
            yield "open", k, hidden, hidden


def one_night(job):
    date, sea, side, eigen, settings, seen, readings, chosen = job
    rows = []
    for kind, number, hidden, scored in chosen:
        test = scored[seen]
        rest = ~hidden[seen]
        if test.sum() < FEWEST:
            continue
        for name, one in settings.items():
            theta = one["reach"], one["size"], one["noise"]
            way = name.split("_")[0]
            keep = (
                None
                if way != "patterns"
                else (eigen[0][: one["count"]], eigen[1][:, : one["count"]])
            )
            said = model.predict(
                way, sea, side, keep, seen[rest], readings[rest], theta, seen[test]
            )
            miss, bar = readings[test] - said.mean, np.hypot(said.sd, one["noise"])
            rows.append(dict(
                night=date, kind=kind, hole=number, side=int(np.median(side[seen[test]])), model=name, readings=int(test.sum()),
                squares=float(miss @ miss), bias=float(miss.sum()), inside=int((np.abs(miss) < 2 * bar).sum()),
                nats=float(-0.5 * ((miss / bar) ** 2 + np.log(2 * np.pi * bar**2)).sum()),
            ))  # fmt: skip
    return rows


def summary(table):
    """Error, coverage and bias per kind of hole, side and model, and every model against the neighbours."""
    out = {}
    groups = {"open": table[table.kind == "open"]}
    for kind in ("strip", "cloud"):
        near = table[table.kind == kind]
        groups |= {
            kind: near,
            f"{kind}_pacific": near[near.side == 0],
            f"{kind}_gulf": near[near.side == 1],
        }
    for name, group in groups.items():
        whole = group.groupby("model")[
            ["readings", "squares", "bias", "inside", "nats"]
        ].sum()
        nights = group.pivot_table(
            index="night", columns="model", values="squares", aggfunc="sum"
        )
        each = group[group.model == "water"].groupby("night")["readings"].sum()
        out[name] = {
            "holes": int((group.model == "water").sum()),
            "readings": int(each.sum()),
            "nights": len(each),
        }
        for one, row in whole.iterrows():
            gain = (
                nights[one] / each - nights["water"] / each
            )  # °C², above zero if the neighbours are better
            out[name][one] = dict(
                rmse=np.sqrt(row.squares / row.readings), bias=row.bias / row.readings, inside=row.inside / row.readings,
                nats=row.nats / row.readings, worse=gain.mean(), worse_error=gain.std(ddof=1) / np.sqrt(len(gain)),
                worse_nights=int((gain > 0).sum()),
            )  # fmt: skip
    return out


if __name__ == "__main__":
    night, sea, side, readings = fit.load()
    away, down = (
        model.from_peninsula(sea, night.land, night.x, night.y),
        model.along(*sea.xy.T),
    )
    settings = json.loads((model.HERE / "fits/settings.json").read_text())
    eigen = np.linalg.eigh(sea.L.toarray())
    every = list(holes(sea, side, away, down))
    jobs = [
        (night.dates[k], sea, side, eigen, settings, *readings[k], every)
        for k in np.flatnonzero(night.use == "test")
    ]
    with ProcessPoolExecutor(4) as pool:
        table = pd.DataFrame(
            [row for rows in pool.map(one_night, jobs) for row in rows]
        )
    table.round(4).to_csv(model.HERE / "fits/hidden.csv", index=False)
    out = summary(table)
    (model.HERE / "fits/hidden.json").write_text(json.dumps(out, indent=1))
    for name, group in out.items():
        print(name, {k: v for k, v in group.items() if not isinstance(v, dict)})
        print(
            pd.DataFrame(
                {k: v for k, v in group.items() if isinstance(v, dict)}
            ).T.round(3)
        )
