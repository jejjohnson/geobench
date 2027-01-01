"""The figures of tutorial 17.10, from the saved numbers. Nothing is computed here."""

from drawing import RULE, bits, draw, fit, np, numbered, packed, thin


FIGURES = {
    "follow": "Walk towards the source",
    "pair": "Two plumes, and what the network makes of them",
    "apart": "How often two are told apart",
    "cuts": "How often one plume is cut",
}
PLAIN = ("flood, peaks 1.5", "flood, peaks 3")


if __name__ == "__main__":
    f = fit("one_each")
    seeds = list(f["best"])
    same = [r for r in f["rows"] if r["rates"][0] == r["rates"][1]]
    of = lambda row, kind: [row[f"{kind} {s}"] for s in seeds]
    mean = lambda rows, key: thin(float(np.mean([r[key] for r in rows])), 3)
    pairs = []
    for apart, p in f["shown"].items():
        a, b = (np.array(p[k]) for k in "ab")
        pairs.append(
            dict(apart=int(apart), map=packed(p["map"], 20), a=bits(a > RULE["seen"]), b=bits(b > RULE["seen"]), sources=p["sources"], mask=bits(p["mask"]),
                 down=packed(p["down"], 50), right=packed(p["right"], 50), plumes=numbered(p["plumes"]), perfect=numbered(p["perfect"]))
        )  # fmt: skip
    draw(
        "one_each",
        "methane-one-each",
        FIGURES,
        dict(
            pairs=pairs,
            apart=[
                dict(apart=r["apart"], **{k: [*(thin(r["ways"][w][k], 3) for w in PLAIN), mean(of(r["ways"], "network"), k), mean(of(r["ways"], "true steps"), k)] for k in ("two", "exact")})
                for r in same
            ],
            cuts=[dict(size=int(k), cut=[*(thin(f["cuts"][w][k]["cut"], 3) for w in PLAIN), mean([x[k] for x in of(f["cuts"], "network")], "cut")]) for k in f["cuts"][PLAIN[0]]],
        ),
    )  # fmt: skip
