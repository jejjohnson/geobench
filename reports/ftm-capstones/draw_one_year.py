"""The figures of tutorial 35.2, from the saved numbers. Nothing is computed here."""

import numpy as np
from figuring import draw, fit, packed, thin


FIGURES = {
    "looks": "A year of looks at one well",
    "chain": "The gas of every day",
    "total": "One year, added up in different ways",
    "forecast": "Hide one satellite",
    "few": "How many looks are enough?",
    "wide": "The fourth satellite sees the whole field",
}


def shown():
    d, tests, wide = fit("year"), fit("year_exam"), fit("wide")
    known = np.array(d.pop("known"))
    first = np.datetime64(d["days"][0])
    hand = d.pop("hand")
    counted = iter(zip(hand["rate"], hand["chance"], strict=True))
    looks = []
    for r in d.pop("looks"):
        at = int((np.datetime64(r["day"]) - first).astype(int))
        if r["usable"]:
            rate, chance = next(counted)
            if not known[at]:
                looks.append([at, r["craft"], rate, chance])
    law = d["law"]
    return thin(
        dict(
            first=d["days"][0],
            days=len(d["days"]),
            looks=looks,
            law={k: law[k] for k in ("mass", "alone", "share", "rate", "band", "on")}
            | dict(growing=law["growing"]),
            crafts=d["crafts"],
            without_end=d["without_end"],
            hand={k: hand[k] for k in ("plumes", "zeros", "over_chance", "error")},
            forecast=d["forecast"],
            few=tests["few"],
            exam={k: tests["exam"][k] for k in ("holds", "levels")},
        ),
        4,
    ) | dict(
        wide=thin({k: wide[k] for k in ("more", "elsewhere", "back", "along")}, 4)
        | dict(
            rows=thin(wide["rows"], 3),
            across=wide["across"],
            maps={k: packed(np.array(wide[k]), 10.0) for k in ("on", "off")},
        )
    )


if __name__ == "__main__":
    draw("one_year", "methane-one-year", FIGURES, shown())
