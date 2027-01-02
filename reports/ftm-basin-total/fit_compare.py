"""The numbers of tutorial 29.4: a list of machines against the sky, for the New Mexico part
of the Permian and for the whole basin, and which error bars would have to be wrong."""

import json

import numpy as np
import pandas as pd
from fit_worlds import NEW_MEXICO, PERMIAN
from wide import HERE

from geobench.tutorials.settings import read_settings


CONFIG = read_settings(__file__)
PARTS = (0.05, 0.5, 0.95)
NINETY = 1.645  # from a spread to half of a 90 % range
KINDS = ("oil_gas", "cows", "waste", "other")


def read(name):
    return json.loads((HERE / f"fits/{name}.json").read_text())


def row(name, kind, when, low, rate, high, **more):
    return dict(name=name, kind=kind, when=when, low=low, rate=rate, high=high, **more)


def spread(r):
    """Half of the 90 % range of a rate's logarithm, as a spread."""
    return np.log(r["high"] / r["low"]) / 2 / NINETY


def pull(a, b):
    """The distance between two rates in units of the error of their difference."""
    return float(np.log(b["rate"] / a["rate"]) / np.hypot(spread(a), spread(b)))


def together(rows, rng):
    """One number from several that don't agree: their errors as stated, and with one more
    spread that each of them has and did not tell (flat prior on a grid)."""
    logs = np.log([r["rate"] for r in rows])
    own = np.array([spread(r) for r in rows])
    weight = 1 / own**2
    mean = (logs * weight).sum() / weight.sum()
    plain = np.exp(mean + np.array([-NINETY, 0, NINETY]) / np.sqrt(weight.sum()))
    misfit = float((weight * (logs - mean) ** 2).sum())
    grid = np.linspace(0, 1.5, 301)
    wide = grid[:, None] ** 2 + own**2
    middle = (logs / wide).sum(1) / (1 / wide).sum(1)
    score = -0.5 * (np.log(wide) + (logs - middle[:, None]) ** 2 / wide).sum(
        1
    ) - 0.5 * np.log((1 / wide).sum(1))
    p = np.exp(score - score.max())
    p /= p.sum()
    k = rng.choice(len(grid), CONFIG["draws"], p=p)
    drawn = middle[k] + rng.standard_normal(len(k)) / np.sqrt((1 / wide).sum(1)[k])
    return dict(
        stated=plain.tolist(),
        misfit=misfit,
        honest=np.exp(np.quantile(drawn, PARTS)).tolist(),
        hidden=np.quantile(grid[k], PARTS).tolist(),
    )


def main():
    rng = np.random.default_rng(CONFIG["seed"])
    account, wide = read("account"), read("wide")
    weekly = pd.read_csv(HERE / "data/weekly.csv")
    with np.load(HERE / "data/ground.npz") as held:
        g = {k: held[k] for k in held.files}
    listed = {
        r: {y: {k: float(m @ g[f"list_{y}_{k}"]) for k in KINDS} for y in (2018, 2020)}
        for r, m in (("new_mexico", NEW_MEXICO), ("permian", PERMIAN))
    }
    box = {k: float(g[f"list_2020_{k}_box"]) for k in KINDS}
    gas = CONFIG["gas"]
    grown = gas["state_2024"] / gas["state_2020"]
    rest = sum(v for k, v in box.items() if k != "oil_gas")
    reach = np.exp(NINETY * CONFIG["list_spread"])
    old, new = box["oil_gas"], box["oil_gas"] * grown
    lines = account["lines"]
    flown, fitted = CONFIG["flown"], CONFIG["fitted"]

    # the published weekly fits, with edge cells by the share inside; their paper's
    # relative error goes with them
    weeks = weekly[(weekly.region == "new_mexico") & (weekly.kind == "all")]
    off = np.exp(NINETY * fitted["error"] / fitted["rate"])
    worlds = wide["worlds"]["new_mexico"]
    ours = wide["weeks"]["new_mexico"]
    chance = wide["redrawn"]["new_mexico"]
    # what made worlds lost to a wrong wind, and the chance of having fewer looks
    few = np.sqrt(wide["looks"] / wide["weeks"]["looks"])
    noise = np.log(chance[2] / chance[0]) / 2 * few
    half = np.hypot(np.log(worlds["share"][2] / worlds["share"][0]) / 2, noise)
    spring = ours / worlds["share"][1]
    small = [v * account["teams"]["whole"] for v in account["teams"]["shares"]]
    teams = float(np.mean(small)) + lines["cows"]
    rows = [
        row("The EPA's list", "list", "2020", old / reach + rest, old + rest, old * reach + rest),
        row("The list, with today's gas", "list", "2024", new / reach + rest, new + rest, new * reach + rest),
        row("Ground teams, scaled", "ground", "2021", small[0] + lines["cows"], teams, small[1] + lines["cows"]),
        row("Seen by the plane", "sky", "spring 2024", *lines["seen"], part=True),
        row("The plane's account", "sky", "spring 2024", *lines["total"]),
        row("TROPOMI, our fit", "sky", "spring 2024", spring * np.exp(-half), spring, spring * np.exp(half)),
        row("TROPOMI, published", "sky", "spring 2024", weeks.rate.mean() / off, weeks.rate.mean(), weeks.rate.mean() * off),
        row("TROPOMI, our fit, the year", "sky", "2024", *worlds["range"]),
        row("MethaneSAT", "sky", "2024 to 2025", None, CONFIG["methanesat_west"] * CONFIG["others"]["MethaneSAT, 2024 to 2025"][0], None),
    ]  # fmt: skip
    for r in rows:
        r["over_list"] = r["rate"] / (new + rest)
    by = {r["name"]: r for r in rows}
    here, plane, sat = (
        by[k] for k in ("The list, with today's gas", "The plane's account", "TROPOMI, our fit")
    )  # fmt: skip
    told = by["TROPOMI, published"]

    # how much of the gas that comes out is lost
    drawn_up = (
        float(g["gas_box"]) * 1e3 * gas["state_2024"] / gas["state_2022"]
    )  # cubic feet in 2024
    made = drawn_up * CONFIG["methane"]["weight"] * CONFIG["methane"]["share"] / 8784e3
    basin = [
        row("The EPA's list", "list", "2020", None, sum(listed["permian"][2020].values()), None),
        row("Ground teams", "ground", "2021", *np.quantile(g["team_gas"].sum(1), PARTS)),
        *(row(k, "sky", k.split(", ")[1], v[1], v[0], v[2]) for k, v in CONFIG["others"].items()),
        row("TROPOMI, our fit", "sky", "2024", *wide["worlds"]["permian"]["range"]),
        row("TROPOMI, published weeks", "sky", "spring 2024", None, weekly[(weekly.region == "permian") & (weekly.kind == "all")].rate.mean(), None),
    ]  # fmt: skip
    out = dict(
        listed=listed,
        box=box,
        rest=rest,
        grown=grown,
        rows=rows,
        basin=basin,
        weeks=weeks[["start", "rate", "touched"]].to_dict("records"),
        loss=dict(
            made=made,
            shares={r["name"]: r["rate"] / made for r in rows},
        ),
        pulls=dict(
            list_plane=pull(here, plane),
            list_satellite=pull(here, sat),
            satellite_plane=pull(sat, plane),
            published_plane=pull(told, plane),
            ours_published=pull(sat, told),
        ),
        # to bring the plane's seen leaks down to the whole list, every wind would have to
        # be wrong by this factor
        wind_wrong=lines["seen"][1] / here["rate"],
        published=flown,
        together=dict(
            sky=together([plane, sat, told], rng),
            all=together([here, plane, sat, told], rng),
        ),
        needed=dict(
            # the list's spread that makes the sky's answer an ordinary miss
            list_spread=float(np.log(told["rate"] / here["rate"])),
        ),
        steps=dict(
            listed=old + rest,
            grown=new + rest,
            sites=lines["small"][1],
            seen=account["plain"]["seen"],
            missed=account["plain"]["missed"],
        ),
    )
    (HERE / "fits/compare.json").write_text(json.dumps(out, default=float))


if __name__ == "__main__":
    main()
