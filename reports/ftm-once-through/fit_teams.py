"""The second half of tutorial 1.1: five teams on leaks that went through a meter."""

import numpy as np
import pandas as pd
from chain import HERE, save

from geobench.tutorials.settings import read_settings


CONFIG = read_settings(__file__)


def summary(ratios, passes, rng):
    """The middle of some ratios and their typical factor, with the 8 of 10 redraws of
    the passes. Teams that looked at the same pass are redrawn together."""
    logs, names = np.log(ratios), np.unique(passes)
    groups = [logs[passes == name] for name in names]
    draws = []
    for _ in range(CONFIG["draws"]):
        some = np.concatenate(
            [groups[k] for k in rng.integers(0, len(names), len(names))]
        )
        draws.append([np.exp(np.median(some)), np.exp(some.std())])
    low, high = np.quantile(draws, [0.1, 0.9], axis=0)
    return dict(
        middle=np.exp(np.median(logs)),
        middle_likely=[low[0], high[0]],
        factor=np.exp(logs.std()),
        off=np.exp(np.sqrt(np.mean(logs**2))),  # the typical factor from the truth
        factor_likely=[low[1], high[1]],
        likely=np.quantile(ratios, [0.1, 0.9]),
    )


if __name__ == "__main__":
    d = pd.read_csv(HERE / "data/tests.csv")
    d["passes"] = d.Satellite + d.Stanford_timestamp
    good = (
        d[["said", "said_told", "said_wind", "said_wind_told", "wind"]]
        .notna()
        .all(axis=1)
    )
    both = d[good]
    passes = both.passes.to_numpy()
    of = lambda a, b: (both[a] / both[b]).to_numpy()
    rng = np.random.default_rng(CONFIG["seed"])
    ratios = dict(
        blind=of("said", "rate"),
        told=of("said_told", "rate"),
        wind=of("said_wind", "wind"),
        wind_told=of("said_wind_told", "wind"),
        swapped=of("said", "rate") * of("wind", "said_wind"),
    )
    save(
        "teams",
        dict(
            count=len(both),
            passes=len(np.unique(passes)),
            left_out=int((~good).sum()),
            rows={k: summary(v, passes, rng) for k, v in ratios.items()},
            by_team={
                name: dict(
                    count=int((both.Team == name).sum()),
                    swapped=np.median(ratios["swapped"][both.Team == name]),
                )
                for name in sorted(both.Team.unique())
            },
            fit=np.corrcoef(np.log(ratios["blind"]), np.log(ratios["wind"]))[0, 1],
            each=[
                row | dict(day=row.pop("Stanford_timestamp")[:10])
                for row in both.drop(columns="passes").to_dict("records")
            ],
        ),
    )
