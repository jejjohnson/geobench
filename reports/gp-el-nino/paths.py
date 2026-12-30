"""A forecast of the next twelve months as whole paths, not month by month. The paths of the GP are compared with paths whose
months are shuffled between the members: each month alone is the same, and so is every score that looks at one month at a
time. At last, a forecast that cries El Niño is scored on the strong El Niños alone."""

import json

import numpy as np
from diagnostix.skill import (
    coverage,
    crps,
    crps_gaussian,
    energy_score,
    rank_histogram,
    threshold_weighted_crps,
)
from model import forecast
from nino import HERE, Record

from geobench.tutorials.settings import read_settings


CONFIG, SETUP = read_settings(__file__), read_settings(HERE / "forecast.py")
LEADS, PAST = SETUP["leads"], SETUP["past"]


if __name__ == "__main__":
    record, fits, rng = (
        Record(),
        json.loads((HERE / "fits/forecast.json").read_text()),
        np.random.default_rng(CONFIG["seed"]),
    )
    starts = record.starts(LEADS)
    seen = record.y[starts[:, None] + np.arange(1, LEADS + 1)]
    mean, C = forecast(
        "season",
        np.array(fits["settings"]["season"]["logs"]),
        record,
        starts,
        PAST,
        LEADS,
    )
    noise = rng.standard_normal((CONFIG["members"], *mean.shape))
    paths = mean + np.einsum(
        "shk,msk->msh", np.linalg.cholesky(C), noise
    )  # member, start, month
    shuffled = rng.permuted(paths, axis=0)
    out = {}
    for name, e in (("paths", paths), ("shuffled", shuffled)):
        row = dict(
            crps=float(crps(e, seen).mean()),
            coverage=float(coverage(e, seen, level=SETUP["level"])),
            energy=float(energy_score(e, seen, axis=-1).mean()),
        )
        for what, of in (
            ("average", lambda v: v.mean(-1)),
            ("highest", lambda v: v.max(-1)),
        ):
            row[what] = dict(
                coverage=float(coverage(of(e), of(seen), level=SETUP["level"])),
                crps=float(crps(of(e), of(seen)).mean()),
                std=float(of(e).std(0).mean()),
                ranks=np.asarray(rank_histogram(of(e), of(seen))).tolist(),
            )
        out[name] = row
        print(
            name,
            {
                k: (
                    round(v, 3)
                    if isinstance(v, float)
                    else {a: round(b, 3) for a, b in v.items() if a != "ranks"}
                )
                for k, v in row.items()
            },
        )
    # one start, for the figure
    year, month = CONFIG["example"]
    k = np.flatnonzero(
        (record.year[starts] == year) & (record.month[starts] == month - 1)
    )
    if not k.size:
        raise ValueError(
            f"paths.example in the settings is not the start of a forecast: {CONFIG['example']}"
        )
    k = int(k[0])
    out["example"] = dict(
        start=int(starts[k]),
        paths=paths[:12, k].round(3).tolist(),
        shuffled=shuffled[:12, k].round(3).tolist(),
    )
    # who is best on the strong El Niños?
    std, high = np.sqrt(np.diagonal(C, axis1=1, axis2=2)), seen > CONFIG["high"]
    louder = mean + CONFIG["shift"]
    out["loud"] = dict(share=float(high.mean()), months=int(high[:, 0].sum()))
    for name, m, e in (
        ("honest", mean, paths),
        ("loud", louder, paths + CONFIG["shift"]),
    ):
        score = np.asarray(crps_gaussian(m, std, seen))
        out["loud"][name] = dict(
            all=float(score.mean()),
            strong=float(score[high].mean()),
            weighted=float(threshold_weighted_crps(e, seen, CONFIG["high"]).mean()),
        )
    print(out["loud"])
    (HERE / "fits/paths.json").write_text(json.dumps(out))
