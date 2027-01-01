"""Writes `data/field.json`: the sites of the square, the plumes that an aircraft saw
over it, and how often each kind of site leaks in the rest of the basin."""

import csv
import json

import numpy as np
from air import HERE
from scipy.cluster.hierarchy import fcluster, linkage
from scipy.spatial import cKDTree

from geobench.tutorials.globe import local_map
from geobench.tutorials.settings import read_settings


CONFIG = read_settings(__file__)
RAW = HERE.parents[1] / "data/raw/permian_looks"
KINDS = [f"{size}, {tanks}" for tanks in ("no tanks", "tanks") for size in "SML"]


def flat(longitude, latitude):
    """Kilometres east and north of the origin."""
    place = np.asarray(latitude, float), np.asarray(longitude, float)
    # a degree along the equator is a little longer than one along a meridian
    east, north = (
        local_map(*place, CONFIG["origin"][::-1], degree=d) for d in (111.32, 110.9)
    )
    return np.stack([east[..., 0], north[..., 1]], -1)


def read(path):
    with open(path, newline="") as f:
        return list(csv.DictReader(f))


def together(places, size):
    """The number of its group for each place, none wider than `size`."""
    return fcluster(linkage(places, "complete"), size, "distance") - 1


def read_sites():
    """Pads that lie close together, as one site: the place, the area and the tanks."""
    pads = [r for r in read(HERE / "data/sites.csv") if r["kind"] == "pad"]
    place = flat([r["longitude"] for r in pads], [r["latitude"] for r in pads])
    group = together(place, CONFIG["merge"])
    area = np.array([float(r["hectares"]) for r in pads])
    tanks = np.array([float(r["tanks"]) for r in pads])
    total = lambda v: np.bincount(group, v)
    middle = np.stack([total(p * area) / total(area) for p in place.T], -1)
    return middle, total(area), total(tanks)


def read_plumes():
    """The plumes that the authors kept, each once."""
    rows = {}
    for k in (1, 2):
        for r in read(RAW / f"plume_download_{k}.csv"):
            if r["status"] != "hidden":
                rows[r["plume_id"]] = r
    box = CONFIG["inside"]
    return [
        r
        for r in rows.values()
        if all(low <= float(r[f"plume_{k}"]) <= high for k, (low, high) in box.items())
    ]


def kind(area, tanks):
    """0 to 2 for small to large sites without tanks, 3 to 5 for those with tanks."""
    return np.digitize(area, CONFIG["hectares"]) + 3 * (tanks > 0)


def chance_of(kinds, leaks):
    """How often each kind leaks, from the kinds of all sites and of those that did."""
    sites, leaking = (np.bincount(v, minlength=len(KINDS)) for v in (kinds, leaks))
    return (leaking + CONFIG["added"]) / (sites + 2 * CONFIG["added"])


def sources_of(plumes):
    """The plumes that start together: their places, the number of its source for each,
    and the middle of every source [km]."""
    at = flat(
        [r["plume_longitude"] for r in plumes], [r["plume_latitude"] for r in plumes]
    )
    group = together(at, CONFIG["source"])
    middle = [np.bincount(group, p) / np.bincount(group) for p in at.T]
    return at, group, np.stack(middle, -1)


if __name__ == "__main__":
    site, area, tanks = read_sites()
    plumes = read_plumes()
    at, group, source = sources_of(plumes)
    count = np.bincount(group)
    days = [
        len({plumes[i]["datetime"][:10] for i in np.flatnonzero(group == g)})
        for g in range(len(count))
    ]
    far, nearest = cKDTree(site).query(source)
    corner = np.array(CONFIG["corner"])
    inside = lambda p: ((p >= corner) & (p < corner + CONFIG["side"])).all(1)

    # how often each kind leaks, from everything outside our square
    of = kind(area, tanks)
    ours = far < CONFIG["near"]
    learn = ours & ~inside(source)
    leaking = np.bincount(of[np.unique(nearest[learn])], minlength=6)
    there = np.bincount(of[~inside(site)], minlength=6)
    chance = chance_of(of[~inside(site)], of[np.unique(nearest[learn])])

    here = inside(site)
    rate = [float(r["emission_auto"] or "nan") for r in plumes]
    rng = np.random.default_rng(CONFIG["blind"]["seed"])
    low, high = site.min(0), site.max(0)
    chance_near = cKDTree(site).query(
        rng.uniform(low, high, (CONFIG["blind"]["places"], 2))
    )[0]
    (HERE / "data").mkdir(exist_ok=True)
    (HERE / "data/field.json").write_text(
        json.dumps(
            dict(
                kinds=KINDS,
                sites=(site[here] - corner).round(4).tolist(),
                hectares=area[here].round(2).tolist(),
                tanks=tanks[here].astype(int).tolist(),
                kind=of[here].tolist(),
                chance=chance.tolist(),
                there=there.tolist(),
                leaking=leaking.tolist(),
                basin=dict(
                    sites=len(site),
                    plumes=len(plumes),
                    sources=len(source),
                    near=float(ours.mean()),
                    by_chance=float((chance_near < CONFIG["near"]).mean()),
                    plumes_near=float(
                        (cKDTree(site).query(at)[0] < CONFIG["near"]).mean()
                    ),
                ),
                # the sources of our square, and those anywhere without a site
                sources=[
                    dict(
                        place=(source[g] - corner).round(4).tolist(),
                        lonlat=[
                            float(
                                np.mean(
                                    [
                                        float(plumes[i][f"plume_{k}"])
                                        for i in np.flatnonzero(group == g)
                                    ]
                                )
                            )
                            for k in ("longitude", "latitude")
                        ],
                        inside=bool(inside(source[g : g + 1])[0]),
                        plumes=int(count[g]),
                        days=days[g],
                        far=float(far[g]),
                        rate=float(np.nanmedian([rate[i] for i in members]))
                        if np.isfinite([rate[i] for i in members]).any()
                        else None,
                        spread=float(
                            np.hypot(*(at[members] - source[g]).T).max() * 1000
                        ),
                    )
                    for g in range(len(source))
                    for members in [np.flatnonzero(group == g)]
                    if inside(source[g : g + 1])[0] or not ours[g]
                ],
            ),
            indent=1,
        )
    )
