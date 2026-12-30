"""Does the temperature help to find a lost float? Hide the fixes of floats we can see, and look.

    pixi run dvc repro reports/gp-every-unknown/dvc.yaml:hide

Only for floats with a fix in the forty days: their fixes from 100 days before to 100 days after are taken away.
"""

import numpy as np
import pandas as pd
from model import HERE, Everything, around, load, readings, sample, where_was_it

from geobench.tutorials.settings import read_settings


CONFIG = read_settings(__file__)


BEFORE, AFTER = CONFIG["before"], CONFIG["after"]  # days
SWEEPS, WARM_UP, SEED = CONFIG["sweeps"], CONFIG["warm_up"], CONFIG["seed"]

if __name__ == "__main__":
    floats, _ = load()
    table, mean, factor = readings()
    truth, hidden = table[["east", "north"]].to_numpy().copy(), []
    for name, rows in table[table["fixed"]].groupby("float"):
        every = floats[(floats["float"] == name) & floats["fixed"]]
        fixes = every[~every["day"].between(BEFORE, AFTER)]
        if (
            (fixes["day"] < BEFORE).sum() < 2
            or (fixes["day"] > AFTER).sum() < 2
            or fixes.loc[fixes["day"] > AFTER, "day"].min()
            - fixes.loc[fixes["day"] < BEFORE, "day"].max()
            > 400
        ):
            continue
        # every profile of the float, since the ones without a fix were placed with the fixes we hide
        i, days = (
            table.index[table["float"] == name].to_numpy(),
            table.loc[table["float"] == name, "day"].to_numpy(),
        )
        near = around(fixes, days.min(), days.max())
        mean[i], factor[np.ix_(i, i)] = where_was_it(
            days, near["day"].to_numpy(), near[["east", "north"]].to_numpy()
        )
        table.loc[i, "fixed"] = False
        hidden.extend(rows.index)
    model, rng = (
        Everything(table, mean, factor, (1, 1, 1), True, True, True, True),
        np.random.default_rng(SEED),
    )
    states = [
        model.unpack(u)[1][hidden]
        for i, u in enumerate(sample(model, np.zeros(model.size), SWEEPS, rng))
        if i >= WARM_UP
    ]
    draws = np.array(states)
    before, after = (
        np.hypot(*(mean[hidden] - truth[hidden]).T),
        np.hypot(*(draws.mean(0) - truth[hidden]).T),
    )
    out = pd.DataFrame(
        dict(
            float=table["float"][hidden],
            off_before=before,
            off_after=after,
            said_before=np.sqrt(np.sum(factor[hidden] ** 2, 1)),
            said_after=np.sqrt(draws.var(0).mean(1)),
        )
    )
    out.to_csv(HERE / "fits/hidden.csv", index=False, float_format="%.2f")
    each = out.assign(lat=table["lat"][hidden].to_numpy()).groupby("float").mean()
    south = np.sqrt(
        np.mean(each.loc[each["lat"] < -60, ["off_before", "off_after"]] ** 2, 0)
    )
    print("floats south of 60 S, km off:", south.round(0).to_dict())
    print(len(hidden), "profiles of", len(each), "floats\n", each.round(0).to_string())
    print(
        "typical (rms, median) km off: from the fixes",
        np.sqrt(np.mean(before**2)).round(1),
        np.median(before).round(1),
        "with the temperature",
        np.sqrt(np.mean(after**2)).round(1),
        np.median(after).round(1),
    )
