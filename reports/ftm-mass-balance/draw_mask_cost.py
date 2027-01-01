"""The figures of tutorial 19.1, from the saved numbers. Nothing is computed here."""

from drawing import draw, fit, reading

from geobench.tutorials.digits import thin


FIGURES = {
    "mask": "Move the line, and the mass moves",
    "circle": "The sum with no mask at all",
    "line": "What a mask keeps, and what it picks up",
    "size": "Small leaks lose most",
}


if __name__ == "__main__":
    f = fit("mask")
    one = f["station"]
    draw(
        "mask_cost",
        "methane-mask-cost",
        FIGURES,
        dict(
            gas=reading(one["gas"]),
            reading=reading(one["reading"]),
            soft=reading(one["soft"]),
            source=one["source"],
            rate=one["rate"],
            total=one["total"],
            noise=f["noise"],
            softNoise=f["soft"],
            kg=f["kg"],
            circles=thin(f["circles"]),
            lines=f["lines"],
            rates=f["rates"],
            recipes=thin(f["recipes"]),
            sizes=thin(f["sizes"]),
        ),
    )
