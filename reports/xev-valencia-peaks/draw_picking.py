"""The figures of tutorial 5.2, from the saved fits. Nothing is fitted here.

pixi run dvc repro reports/xev-valencia-peaks/dvc.yaml:draw_picking
"""

import json

from figures import draw
from peaks import HERE

from geobench.tutorials.figures import rounded


FIGURES = {
    "further": "How much further does it go?",
    "stable": "Does the law stay the same?",
    "lineup": "Which one is València?",
    "levels": "One answer for each line",
    "rules": "Who picks the best line?",
}


if __name__ == "__main__":
    fit = json.loads((HERE / "fits/choice.json").read_text())
    rules = json.loads((HERE / "fits/rules.json").read_text())
    draw(
        "picking_threshold",
        "xev_picking_threshold.md",
        "valencia-threshold",
        FIGURES,
        dict(
            record=dict(line=fit["line"]),
            sweep={
                "line": rounded([r["line"] for r in fit["sweep"]], 0),
                "many": [r["many"] for r in fit["sweep"]],
                **{
                    k: [rounded(r[k], d) for r in fit["sweep"]]
                    for k, d in (("mean", 2), ("shape", 3), ("scale", 2))
                },
            },
            made=[
                dict(
                    line=round(m["line"], 1),
                    lines=rounded(m["lines"], 0),
                    **{k: rounded(m[k], 1) for k in ("seen", "low", "high", "middle")},
                    examples=[rounded(e, 1) for e in m["examples"]],
                )
                for m in fit["made"]
            ],
            lines=fit["lines"],
            rows=[
                dict(
                    many=r["many"],
                    level=rounded(r["level"], 1),
                    shape=rounded(r["shape"], 3),
                    fits=r["fits"],
                )
                for r in fit["rows"]
            ],
            weight=rounded(fit["weight"], 4),
            chosen=fit["chosen"],
            told={k: rounded(v, 1) for k, v in fit["told"].items()},
            rules=[
                dict(
                    climate=c["climate"],
                    truth=round(c["truth"], 1),
                    chosen=c["chosen"],
                    rules={
                        k: {
                            **{q: round(v[q], 3) for q in ("holds", "low", "high")},
                            **{q: round(v[q], 1) for q in ("wide", "bias", "error")},
                            "middles": rounded(v["middles"], 0),
                        }
                        for k, v in c["rules"].items()
                    },
                )
                for c in rules
            ],
        ),
    )
