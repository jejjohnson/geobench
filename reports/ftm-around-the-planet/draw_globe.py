"""The figures of tutorial 32.1, from the saved numbers. Nothing is computed here."""

from drawing import draw, fit, packed

from geobench.tutorials.digits import thin


FIGURES = {
    "boxes": "Boxes get thin towards the poles",
    "even": "An evenly mixed gas that doesn't stay even",
    "push": "A small push that mends the wind",
    "ball": "A hill of gas, once around the world",
    "puff": "One million tonnes, day by day",
    "across": "Who gets across the equator",
    "daily": "Eight winds a day, or one",
}


if __name__ == "__main__":
    f = fit("globe")
    ball = {
        angle: dict(
            start=packed(both["first"]["start"], 1.0),
            **{way: packed(run["end"], 1.0) for way, run in both.items()},
            numbers={
                way: {k: run[k] for k in ("top", "off")} for way, run in both.items()
            },
        )
        for angle, both in f["ball"].items()
    }
    parts = f["parts"]
    keep = range(0, len(f["puffs"]["days"]))
    top = max(map(max, parts["fine"]))
    draw(
        "globe",
        "methane-around-the-planet",
        FIGURES,
        dict(
            thin=thin(f["thin"]),
            even=dict(thin(f["even"]), seen=packed(f["even"]["seen"][:6], 1000)),
            push=thin(f["push"]),
            ball=ball,
            puffs=dict(
                thin({k: v for k, v in f["puffs"].items() if k != "uneven"}),
                days=[f["puffs"]["days"][k] for k in keep],
                seen=packed([[p[k] for k in keep] for p in f["puffs"]["seen"]], 300),
            ),
            parts=dict(
                maps=packed([parts["fine"], parts["rough"]]),
                top=thin(top),
                **{k: parts[k] for k in ("days", "alike", "off", "place")},
            ),
        ),
    )
