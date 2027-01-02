"""The figures of tutorial 33.2, from the saved numbers. Nothing is computed here."""

import numpy as np
from drawing import WORDS, draw, fit, packed

from geobench.tutorials.digits import thin


FIGURES = {
    "feet": "Who could have made this reading?",
    "twice": "The same number, forwards and backwards",
    "memory": "A Tg of January, as the air forgets it",
    "rounds": "Round by round",
    "change": "What the year asks of each box",
    "against": "Boxes against regions",
}


if __name__ == "__main__":
    f = fit("backwards")
    change = {k: np.array(v["change"]) for k, v in f["cases"].items()}
    label = lambda s: [s.split(":")[0], WORDS[s.split(":")[1]]]
    draw(
        "backwards",
        "methane-backwards",
        FIGURES,
        dict(
            feet=dict(
                names=f["feet"]["names"],
                maps=packed(f["feet"]["maps"]),
                most=thin(np.abs(np.array(f["feet"]["maps"])).max((2, 3))),
            ),
            twice=dict(
                points=thin(f["twice"]["points"], 5),
                count=f["twice"]["count"],
                worst=thin(f["twice"]["worst"], 2),
                pairs=[
                    [a, *label(b), c, float(f"{d:.7g}"), float(f"{e:.7g}")]
                    for a, b, c, d, e in f["twice"]["pairs"]
                ],
            ),
            memory=[
                dict(thin(m), source=[m["source"][0], WORDS[m["source"][1]]])
                for m in f["memory"]
            ],
            rounds=thin(f["rounds"]),
            path=packed(f["path"], 3.0),
            change=dict(
                maps=packed(
                    [
                        change["all"],
                        change["satellite"],
                        change["known"],
                        np.array(f["known"]["true"]),
                    ],
                    3.0,
                ),
                usual=packed(f["usual"]),
            ),
            miss=thin(f["known"]["miss_path"]),
            cases=thin(
                {
                    k: {
                        n: v[n] for n in ("boxes", "regions", "sd", "prior_sd", "whole")
                    }
                    for k, v in f["cases"].items()
                }
            ),
            truth=thin(f["known"]["by_source"]),
            prior=thin(f["prior"]),
        ),
        f["sources"],
        f["map"],
    )
