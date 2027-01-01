"""The figures of tutorial 17.8, from the saved numbers. Nothing is computed here."""

from drawing import bits, draw, fit, packed, thin


FIGURES = {
    "cone": "Look where the wind goes",
    "looks": "Ask one place instead of the whole map",
    "width": "How wide a cone?",
    "turned": "When the wind is wrong",
}


if __name__ == "__main__":
    f = fit("wind_cone")
    of = lambda half, low, p: next(r for r in f["rows"] if (r["half_angle"], r["low"], r["chance"]) == (half, low, p))
    best = lambda half, p: min(r["half"] for r in f["rows"] if (r["half_angle"], r["chance"]) == (half, p) and r["low"] in f["wide"])
    places = [
        [dict(rate=round(f["rates"][int(j)]), map=packed(s["map"], 20), truth=bits(s["truth"]), source=s["source"], angle=s["angle"]) for j, s in p.items()]
        for p in f["shown"].values()
    ]  # fmt: skip
    halves = (10, 20, 30, 45, 60, 90, 180)
    draw(
        "wind_cone",
        "methane-wind-cone",
        FIGURES,
        dict(
            places=places,
            line=thin(of(30.0, 0.5, 0.01)["line"], 3),
            rates=thin(f["rates"], 3),
            whole=thin({k: f["whole"][k] for k in ("share", "half")}, 3),
            looks=[dict(chance=p, **thin({k: of(30.0, 0.5, p)[k] for k in ("share", "half", "line")}, 3)) for p in (0.003, 0.01, 0.03, 0.1)],
            width=[dict(half_angle=h, found=[thin(best(h, p), 3) for p in (0.01, 0.1)]) for h in halves],
            turned={str(int(h)): [dict(turn=r["turn"], half=thin(r["half"], 3)) for r in f["turned"] if r["half_angle"] == h] for h in (15.0, 30.0, 60.0)},
        ),
    )  # fmt: skip
