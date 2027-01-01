"""The figures of tutorial 17.13, from the saved numbers. Nothing is computed here."""

from drawing import bits, draw, fit, np, packed, thin


FIGURES = {
    "members": "Eight opinions about one leak",
    "trust": "Is the mean more honest?",
    "teams": "How many networks do you need?",
    "gas": "Does the quarrel cover the error?",
}


if __name__ == "__main__":
    f = fit("ensemble")
    teams = {}
    for t in f["teams"]:
        teams.setdefault(t["size"], []).append(t)
    shown = [
        dict(rate=r, map=packed(s["map"], 20), truth=bits(s["truth"]), members=[packed(m, 100) for m in s["members"]])
        for r, s in zip((176, 311, 548), f["shown"].values(), strict=True)
    ]  # fmt: skip
    draw(
        "ensemble",
        "methane-ensemble",
        FIGURES,
        dict(
            shown=shown,
            trust={k: [dict(said=a, was=b) for a, b in zip(thin(t["said"], 4), thin(t["was"], 4), strict=True)] for k, t in zip(("one", "all"), (f["trust"]["1"], f["trust"][str(max(teams))]), strict=True)},
            votes=[thin(f["votes"][str(n)][1], 3) for n in range(max(teams) + 1)],
            teams=[dict(size=k, half=[round(t["two"]["half"]) for t in v], strict=[round(t["one"]["half"]) for t in v], overlap=[thin(float(np.mean(t["two"]["all"])), 3) for t in v], all=thin(np.mean([t["two"]["all"] for t in v], 0), 3)) for k, v in sorted(teams.items())],
            gas=[dict(rate=int(k), **thin({n: m[n] for n in ("inside", "under", "width")}, 3)) for k, m in f["mass"].items()],
        ),
    )  # fmt: skip
