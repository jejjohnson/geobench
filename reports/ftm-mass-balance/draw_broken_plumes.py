"""The figures of tutorial 19.5, from the saved numbers. Nothing is computed here."""

from drawing import draw, fit, flat, reading

from geobench.tutorials.digits import thin


FIGURES = {
    "edge": "A plume that leaves the picture",
    "strip": "A plume with a hole",
    "strips": "Three ways to handle the hole",
    "two": "Two leaks, one mask",
    "second": "How large the second leak must be",
    "shared": "Published leaks that share their gas",
}


if __name__ == "__main__":
    f = fit("cut")
    one, both = f["shown"], f["shown"]["second"]
    draw(
        "broken_plumes",
        "methane-broken-plumes",
        FIGURES,
        dict(
            rate=one["rate"],
            wind=one["wind"],
            source=one["source"],
            reading=reading(one["reading"]),
            mask=flat(one["mask"]),
            cuts=thin(one["edges"]),
            edges=thin(f["edges"]),
            strips=[
                dict(
                    wide=s["wide"],
                    of=thin(s["of"]),
                    first=flat(s["first"]),
                    all=flat(s["all"]),
                )
                for s in one["strips"]
            ],
            blind=thin(f["strips"]),
            second=dict(
                reading=reading(both["reading"]),
                mask=flat(both["mask"]),
                way=thin(both["way"]),
                through=thin(both["through"]),
                of=thin(both["of"]),
            ),
            rule=f["rule"],
            seconds=thin(f["seconds"]),
            shared=[
                thin({k: v for k, v in s.items() if k != "picture"})
                | dict(
                    reading=reading(s["picture"]["reading"]),
                    mask=flat(s["picture"]["mask"]),
                    leaks=s["picture"]["leaks"],
                )
                for s in f["shared"]
            ],
        ),
    )
