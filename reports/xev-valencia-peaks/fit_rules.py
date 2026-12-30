"""Tutorial 5.2: the rules that choose the line, on made-up climates whose storm of 100 years is known. Writes `fits/rules.json`."""

import json

import numpy as np
from choice import LINES, ask
from peaks import CONFIG as SHARED, HERE, YEARS
from pyrox_xtreme.primitives import gpd_icdf, gpd_survival

from geobench.tutorials.runs import run_jobs
from geobench.tutorials.settings import read_settings


CONFIG = read_settings(__file__)


def size(climate, share):
    """The storm that a share of the storms goes beyond, mm."""
    law, share = CONFIG["climates"][climate], np.asarray(share, float)
    if "power" in law:
        return LINES[0] + law["scale"] * (-np.log(share)) ** (1 / law["power"])
    pieces, left, out = law["pieces"], 1.0, np.zeros_like(share)
    ends = [p[0] for p in pieces[1:]] + [np.inf]
    for (start, scale, shape), end in zip(pieces, ends, strict=True):
        here = share <= left
        z = start + np.asarray(gpd_icdf(1 - np.minimum(share / left, 1), scale, shape))
        out = np.where(here, z, out)
        if np.isfinite(end):
            left *= float(gpd_survival(end - start, scale, shape))
    return out


def truth(climate):
    """The storm of 100 years."""
    return float(size(climate, YEARS / CONFIG["storms"] / SHARED["period"]))


def trial(climate, first, table):
    """A few records of a climate, and what every rule says of the storm of 100 years."""
    out = []
    for k in range(first, first + CONFIG["batch"]):
        rng = np.random.default_rng(
            [CONFIG["seed"], list(CONFIG["climates"]).index(climate), k]
        )
        z = size(climate, rng.uniform(size=rng.poisson(CONFIG["storms"])))
        found = ask([z[z > u] for u in LINES], table)
        told = {
            f"{u:g}": found["rows"][int(np.argmin(np.abs(LINES - u)))]["level"]
            for u in CONFIG["fixed"]
        }
        told |= found["told"]
        out.append(dict(told=told, chosen=found["chosen"]))
    return dict(climate=climate, records=out)


def score(climate, records):
    """For each rule: how often its range holds the truth, how wide it is, and how far its middle is off."""
    z, out = truth(climate), {}
    for rule in records[0]["told"]:
        t = np.array([r["told"][rule] for r in records])
        out[rule] = dict(
            holds=float(((t[:, 1] <= z) & (z <= t[:, 2])).mean()),
            low=float((t[:, 2] < z).mean()),
            high=float((t[:, 1] > z).mean()),
            wide=float(np.median(t[:, 2] - t[:, 1])),
            bias=float(np.median(t[:, 0]) - z),
            error=float(np.sqrt(np.mean((t[:, 0] - z) ** 2))),
            middles=np.sort(t[:, 0]).tolist(),
        )
    chosen = {
        rule: np.bincount(
            [r["chosen"][rule] for r in records], minlength=len(LINES)
        ).tolist()
        for rule in records[0]["chosen"]
    }
    return dict(climate=climate, truth=z, rules=out, chosen=chosen)


if __name__ == "__main__":
    table = json.loads((HERE / "fits/choice.json").read_text())["table"]
    jobs = [
        (c, k, table)
        for c in CONFIG["climates"]
        for k in range(0, CONFIG["records"], CONFIG["batch"])
    ]
    done = run_jobs(trial, jobs, cores=CONFIG["cores"])
    out = [
        score(c, [r for d in done if d["climate"] == c for r in d["records"]])
        for c in CONFIG["climates"]
    ]
    (HERE / "fits/rules.json").write_text(json.dumps(out, indent=1))
    for row in out:
        print(row["climate"], round(row["truth"]), row["chosen"])
        for rule, s in row["rules"].items():
            print(
                f"  {rule:8} holds {s['holds']:.2f} low {s['low']:.2f} high {s['high']:.2f} wide {s['wide']:.0f} bias {s['bias']:.0f} error {s['error']:.0f}"
            )
