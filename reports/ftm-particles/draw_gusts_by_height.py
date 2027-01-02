"""The figures of tutorial 5.2, from the saved numbers. Nothing is computed here."""

from drawing import draw, fit
from fit_mixed import CONFIG as MIXED
from fit_plain import CONFIG as PLAIN

from geobench.tutorials.digits import thin


FIGURES = {
    "recipes": "Three recipes for a gust",
    "mixed": "Mixed air must stay mixed",
    "plain": "Three recipes on the plain",
    "towers": "On the towers at 100 m",
}


if __name__ == "__main__":
    mixed, plain = fit("mixed"), fit("plain")
    best = {k: f"{k} {PLAIN['shown']:g}" for k in ("law", "walk")}
    rule, rows = PLAIN["towers"], plain["towers"]["rows"]
    keep = ("middle", "by_arc", "likely", "twofold", "factor")
    draw(
        "gusts_by_height",
        "methane-gusts-by-height",
        FIGURES,
        thin(
            dict(
                arcs=plain["arcs"],
                releases=plain["releases"],
                mixed=mixed | dict(top=MIXED["air"]["height"]),
                groups={
                    g: {n: {k: r[k] for k in keep} for n, r in group.items() if n in ("plumax", "flexpart", "letters", *best.values())}
                    for g, group in plain["groups"].items()
                },
                law=best["law"],
                walk=best["walk"],
                towers=dict(
                    heights=plain["towers"]["heights"],
                    edges=rule["edges"],
                    rows=[
                        dict(run=k, words=f"{k}, by {'day' if rows[k]['warm'] else 'night'}", seen=rows[k]["seen"], plumax=rows[k]["plumax"], law=rows[k][best["law"]])
                        for k in rule["shown"]
                    ],
                ),
            )
        ),
    )
