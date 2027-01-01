"""The numbers of tutorial 24.4: a plume that no site explains, and where to look."""

import json

import numpy as np
from field import SIDE, Field
from scipy.special import logsumexp
from which import CONFIG as SHARED, LEARNED, ranked, read_cases, save
from who import PLACES, chances, near_by

from geobench.tutorials.settings import read_settings


CONFIG = read_settings(__file__)
AREA = (PLACES[1] - PLACES[0]) ** 2 / 1e6  # km2 of one place


def region(log_chance):
    """The fewest places that hold a share of the chance."""
    p = np.exp(log_chance - logsumexp(log_chance)).ravel()
    order = np.argsort(-p)
    enough = np.searchsorted(np.cumsum(p[order]), CONFIG["region"]) + 1
    inside = np.zeros(p.size, bool)
    inside[order[:enough]] = True
    return inside.reshape(log_chance.shape)


if __name__ == "__main__":
    field = Field()
    flat = np.ones(len(field.sites))
    slack = json.loads(LEARNED.read_text())["slack"]
    none = {
        name: np.array([ranked(c, field)[0] for c in read_cases(name)])
        for name in ("sites", "nobody")
    }
    lines = np.linspace(0.01, 0.99, CONFIG["lines"])
    curve = {n: (p[:, None] > lines).mean(0).tolist() for n, p in none.items()}

    # several plumes from the same place
    again = read_cases("again")
    places_ = np.array([c["place"] for c in again])
    each = int(np.sum(np.all(places_ == places_[0], 1)))
    groups = [again[i : i + each] for i in range(0, len(again), each)]
    steps = [[] for _ in range(each)]
    films = []
    for g in groups:
        total, film = 0.0, []
        for n, case in enumerate(g):
            total = total + near_by(case["places"].astype(float), slack)
            # the slack is in the map already
            p = chances(total, field.sites, flat, SHARED["nobody"], 0.0)
            # where nobody's leak could be: everywhere but at the sites we have
            where = region(total)
            hit = where[
                int(g[0]["place"][1] / SIDE * len(PLACES)),
                int(g[0]["place"][0] / SIDE * len(PLACES)),
            ]
            steps[n].append([p[0], where.sum() * AREA, float(hit)])
            film.append(
                dict(nobody=float(p[0]), area=float(where.sum() * AREA), where=where)
            )
        films.append(film)
    table = np.array(steps)  # (plumes, place, number)
    d = CONFIG["detector"]
    whole = (SIDE / 1000) ** 2

    def look(area, holds=CONFIG["region"]):
        """False finds in an area, and what a find is worth, if the area holds the leak
        with some chance."""
        true, extra = d["finds"] * holds, d["extra"] * area
        return dict(extra=float(extra), right=float(true / (true + extra)))

    areas = np.median(table[:, :, 1], 1)
    out = dict(
        nobody=table[:, :, 0].mean(1).tolist(),
        sure=(table[:, :, 0] > 0.9).mean(1).tolist(),
        area=areas.tolist(),
        likely=np.quantile(table[:, :, 1], [0.1, 0.9], 1).T.tolist(),
        held=table[:, :, 2].mean(1).tolist(),
    )
    k = int(np.argsort(table[-1, :, 1])[len(groups) // 2])
    shown = dict(
        place=groups[k][0]["place"].tolist(),
        seen=[c["seen"].tolist() for c in groups[k]],
        told=[[float(c["told_turn"]), float(c["told_wind"])] for c in groups[k]],
        film=[
            dict(
                nobody=f["nobody"],
                area=f["area"],
                where="".join(map(str, f["where"].astype(int).ravel())),
            )
            for f in films[k]
        ],
    )
    rule = CONFIG["real"]
    save(
        "nobody",
        lines=lines.tolist(),
        curve=curve,
        again=out,
        places=len(groups),
        search=dict(whole=look(whole, 1.0), one=look(areas[0]), all=look(areas[-1])),
        shown=shown,
        real=[
            s
            for s in field.all["sources"]
            if s["far"] > rule["far"] and s["plumes"] >= rule["plumes"]
        ],
    )
    print(
        {
            n: [round(float((p > t).mean()), 2) for t in (0.2, 0.5, 0.8, 0.9)]
            for n, p in none.items()
        }
    )
    print(out, look(whole, 1.0), look(areas[0]), look(areas[-1]))
