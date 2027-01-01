"""The figures of tutorial 17.6, from the saved numbers. Nothing is computed here."""

from drawing import RULE, bits, draw, fit, np, numbered, packed, thin


FIGURES = {
    "basins": "Flood a cut through two plumes",
    "pair": "Two plumes, closer and closer",
    "apart": "How often two are told apart",
    "cuts": "How often one plume is cut in two",
}
WAYS = {
    "touching pixels": "touching pixels",
    "flood, peaks 1.5": "flood from the peaks",
    "flood, sources": "flood from known sources",
}


if __name__ == "__main__":
    f = fit("touching")
    same = [r for r in f["rows"] if r["rates"][0] == r["rates"][1]]
    pairs = []
    for apart, p in f["shown"].items():
        a, b = (np.array(p[k]) for k in "ab")
        pairs.append(
            dict(apart=int(apart), map=packed(p["map"], 20), a=bits(a > RULE["seen"]), b=bits(b > RULE["seen"]), sources=p["sources"],
                 ways=[dict(words=w, parts=numbered(p[n])) for n, w in WAYS.items()])
        )  # fmt: skip
    draw(
        "touching",
        "methane-touching",
        FIGURES,
        dict(
            pairs=pairs,
            apart=[dict(apart=r["apart"], **{k: [thin(r["ways"][n][k], 3) for n in WAYS] for k in ("two", "exact", "share")}) for r in same],
            cuts=thin(f["cuts"], 3),
        ),
    )  # fmt: skip
