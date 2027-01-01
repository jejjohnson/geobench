"""The figures of tutorial 18.5, from the saved numbers. Nothing is computed here."""

from drawing import bits, draw, fit

from geobench.tutorials.digits import thin


FIGURES = {
    "shapes": "Plumes, false finds and their skeletons",
    "numbers": "Size and stretch of every candidate",
    "gate": "What a gate on the shape lets through",
    "chances": "Which number tells a plume from a false find",
}
KEEP = ("area", "skeleton", "major", "ratio", "width", "stretch")


if __name__ == "__main__":
    f = fit("shape")
    draw(
        "shape",
        FIGURES,
        dict(
            pictures={
                kind: [
                    thin({k: p[k] for k in KEEP}, 3)
                    | dict(
                        rows=len(p["mask"]),
                        columns=len(p["mask"][0]),
                        mask=bits(p["mask"]),
                        bone=bits(p["bone"]),
                    )
                    for p in v
                ]
                for kind, v in f["pictures"].items()
            },
            numbers={
                kind: [thin([m["area"], m["stretch"], m["ratio"]], 3) for m in v]
                for kind, v in f["numbers"].items()
            },
            gates=f["gates"],
            chances=thin(f["chances"], 3),
            alike=thin(f["alike"], 3),
            alike_count=f["alike_count"],
        ),
    )
    print(f["gates"], f["alike_count"])
