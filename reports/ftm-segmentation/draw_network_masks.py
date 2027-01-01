"""The figures of tutorial 17.9, from the saved numbers. Nothing is computed here."""

from drawing import draw, fit, leak, packed, thin, variation, way


FIGURES = {
    "says": "Where do you cut a probability?",
    "trust": "Are its probabilities honest?",
    "toy": "The best cut isn't one half",
    "sizes": "One line or two",
}


if __name__ == "__main__":
    f, other = fit("network_masks"), variation()
    trust = {k: [dict(said=a, was=b) for a, b in zip(f["trust"][k]["said"], f["trust"][k]["was"], strict=True)] for k in ("before", "after")}
    rows = f["rows"]
    draw(
        "network_masks",
        "methane-network-masks",
        FIGURES,
        dict(
            leaks=[[dict(**p, says=packed(z, 10)) for p, z in zip(leak(n), f["shown"][n], strict=True)] for n in ("straight", "bent", "split")],
            strict=rows["promise"]["line"],
            high=rows["two lines"]["high"],
            trust=thin(trust, 4),
            toy=thin({k: f["toy"][k] for k in ("grid", "cut", "dice")}, 4),
            ways=[
                way("one strict line", "f4", rows["promise"]),
                way("two lines", "f1", rows["two lines"]),
                way("one half, 30 false pieces", "f3", rows["half"], dash=True),
                way("total variation, two lines", "muted", other),
            ],
        ),
    )  # fmt: skip
