"""The figures of tutorial 9.5, from the saved numbers. Nothing is computed here."""

import numpy as np
from figures import draw, fit

from geobench.tutorials.digits import thin


FIGURES = {
    "kernels": "A kilogram of methane counts more near the ground",
    "network": "The whole model, copied into 3,227 numbers",
    "learn": "What the slopes are worth",
    "said": "The plume's slope, true and said",
}


if __name__ == "__main__":
    s, e = fit("slopes"), fit("emulator")
    b = e["strongest"]
    draw(
        "slopes",
        "methane-slopes",
        FIGURES,
        dict(
            thin(
                {k: e[k] for k in ("names", "low", "high", "centres", "parameters")}, 6
            ),
            z=thin(s["z"]),
            kernels={
                n: dict(
                    ratio=thin((np.array(v["per_kg"]) / v["mean"]).tolist()),
                    whole=thin(v["whole"]),
                )
                for n, v in s["bands"].items()
            },
            strongest=b,
            net=thin(e["weights"]["slopes"], 6),
            rows=[
                dict(
                    runs=r["runs"],
                    way=r["way"],
                    **{
                        p: thin({k: r[p][k] for k in ("light", "whole", "read")})
                        for p in ("test", "outside")
                    },
                )
                for r in e["rows"]
            ],
            truth=thin([1e5 * row[b] for row in e["truth"]]),
            said={k: thin([1e5 * row[b] for row in v]) for k, v in e["said"].items()},
        ),
    )
