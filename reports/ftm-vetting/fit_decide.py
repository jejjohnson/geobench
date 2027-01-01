"""Tutorial 18.9, the decision: one cut for everybody, a p-value from the scene, or a
ratio of likelihoods with the covariance of the scene, on the candidates of
`fit_zoo.py`."""

import numpy as np
from candidates import TEST, honest, save
from fit_ratio import zoo
from numpy.polynomial.legendre import legvander

from geobench.tutorials.settings import read_settings


CONFIG = read_settings(__file__)
KEEP = ("kind", "rate", "name", "pixels", "top", "p", "gas", "at")


def covariance(ln, of, floor=1e-12):
    """What ln(ratio) does where no candidate is, and how loud it is for each
    candidate: the copies of a small candidate scatter more, so each has its scale."""
    names = np.unique(of)
    groups = [ln[of == k] for k in names]
    scale = np.array([np.sqrt((g**2).mean()) for g in groups])
    for _ in range(CONFIG["rounds"]):
        even = np.concatenate([g / s for g, s in zip(groups, scale, strict=True)])
        inverse = np.linalg.inv(np.cov(even.T) + floor * np.eye(ln.shape[1]))
        scale = np.array([loudness(g, inverse) for g in groups])
    return inverse, np.cov(even.T)


def loudness(ln, inverse):
    """How many times louder some copies are than the covariance says."""
    return float(np.sqrt(np.einsum("ib,bc,ic->", ln, inverse, ln) / ln.size))


def likelihoods(ln, inverse, prints, curve):
    """Misfits of ln(ratio) without gas and with the best amount of it, in units of the
    covariance, after any smooth curve: generalized least squares."""
    a = inverse @ curve
    w = inverse - a @ np.linalg.solve(curve.T @ a, a.T)
    alone = np.einsum("ib,bc,ic->i", ln, w, ln)
    g = prints @ w
    better = 2 * ln @ g.T - np.einsum("gb,gb->g", g, prints)
    best = better.argmax(1)
    return alone, alone - better[np.arange(len(ln)), best], best


def judged(name):
    """Every score of every candidate of a scene."""
    rows, f = zoo(name)
    rows = rows["candidates"]
    nm, of = f["nm"], f["of"]
    x = 2 * (nm - nm[0]) / (nm[-1] - nm[0]) - 1
    curve = legvander(x, CONFIG["degree"])
    ln, copies, prints = np.log(f["ratio"]), np.log(f["copies"]), np.log(f["table"])
    plain = np.array([r["rate"] == 0 for r in rows])
    out = []
    # The covariance that judges a candidate comes from the copies of the other half
    halves = []
    for half in (0, 1):
        use = plain[of] & (of % 2 != half)
        halves.append(covariance(copies[use], of[use])[0])
    for i, row in enumerate(rows):
        inverse, mine = halves[i % 2], copies[of == i]
        one = likelihoods(ln[i : i + 1], inverse, prints, curve)
        scale = loudness(mine, inverse)
        rest = likelihoods(mine, inverse, prints, curve)
        size = len(nm) - curve.shape[1] - 1
        ratio = float(one[0][0] / one[1][0])
        out.append(
            {
                k: row[k]
                for k in ("kind", "rate", "name", "pixels", "top", "p", "gas", "at")
            }
            | dict(
                misfit=row["misfit"][str(TEST["degree"])],
                more=float((one[0][0] - one[1][0]) / scale**2),  # 2 ln of the ratio
                chi=float(one[1][0] / scale**2 / size),
                ratio=ratio,
                ratio_p=honest(-ratio, -rest[0] / rest[1]),
                found=float(f["grid"][one[2][0]]),
                plain=float(row["found"]),
            )
        )
    use = plain[of]
    _, all_ = covariance(copies[use], of[use])
    flat = np.eye(len(nm)) - curve @ np.linalg.pinv(curve)  # takes the smooth curve out
    all_ = flat @ all_ @ flat
    spread = np.sqrt(np.diag(all_))
    return out, all_ / np.outer(spread, spread), nm


SIGN = dict(misfit=-1, more=1, ratio=1, top=1, pixels=1)  # more of it is more like gas


def kept(rows, key, share):
    """The cut that lets this share of the false finds through, and what it keeps."""

    def of(kind):
        return SIGN[key] * np.array([r[key] for r in rows if r["kind"] == kind])

    false = np.sort(of("false"))[::-1]
    cut = false[int(share * len(false))]
    return cut, of


def compare(rows):
    """For each score: the share of the leaks kept, and of the published plumes, if so
    many of the false finds may pass; and the whole curve."""
    out = {}
    rates = sorted({r["rate"] for r in rows if r["kind"] == "leak"})
    for key in SIGN:
        out[key] = dict(curve=[], rates={})
        for share in CONFIG["passes"]:
            cut, of = kept(rows, key, share)
            out[key]["curve"].append([float(share), float((of("leak") > cut).mean())])
        cut, _ = kept(rows, key, CONFIG["at"])
        for kind, rate in [("leak", r) for r in rates] + [("known", 0.0)]:
            some = [r[key] for r in rows if r["kind"] == kind and r["rate"] == rate]
            if some:
                good = SIGN[key] * np.array(some) > cut
                out[key]["rates"]["known" if kind == "known" else round(rate)] = [
                    int(good.sum()),
                    len(some),
                ]
        out[key]["cut"] = float(SIGN[key] * cut)
    return out


def moved(tables):
    """A cut that was learned in one scene, used in another: what passes there."""
    out = {}
    for key in ("misfit", "ratio", "more"):
        for home, rows in tables.items():
            cut, _ = kept(rows, key, CONFIG["at"])
            for away, other in tables.items():
                good = {
                    kind: np.mean(
                        [SIGN[key] * r[key] > cut for r in other if r["kind"] == kind]
                    )
                    for kind in ("false", "leak")
                }
                out[f"{key} {home} {away}"] = {k: float(v) for k, v in good.items()}
    return out


def without(rows, place):
    """The candidates without the false finds of one place."""
    (r0, r1), (c0, c1) = place

    def there(row, column):
        return r0 <= row <= r1 and c0 <= column <= c1

    return [r for r in rows if r["kind"] != "false" or not there(*r["at"])]


if __name__ == "__main__":
    tables, alike, nm = {}, {}, {}
    for name in CONFIG["scenes"]:
        tables[name], alike[name], nm[name] = judged(name)
    fixed = {}
    for name, rows in tables.items():
        for words, rule in {
            "one cut": lambda r: r["misfit"] < CONFIG["cut"],
            "p-value": lambda r: r["p"] <= CONFIG["level"],
            "p-value of the ratio": lambda r: r["ratio_p"] <= CONFIG["level"],
        }.items():
            kinds = {(r["kind"], round(r["rate"])) for r in rows}
            fixed[f"{words} {name}"] = {
                f"{k} {rate}": [sum(rule(r) for r in s), len(s)]
                for k, rate in kinds
                if (
                    s := [r for r in rows if (r["kind"], round(r["rate"])) == (k, rate)]
                )
            }
    result = {name: compare(rows) for name, rows in tables.items()}
    apart = {n: compare(without(tables[n], b)) for n, b in CONFIG["apart"].items()}
    save(
        "decide",
        dict(
            tables=tables,
            nm={k: v.tolist() for k, v in nm.items()},
            alike={k: v.round(3).tolist() for k, v in alike.items()},
            fixed=fixed,
            compare=result,
            moved=moved(tables),
            apart=apart,
            at=CONFIG["at"],
        ),
    )
    for name, r in result.items():
        for key, v in r.items():
            print(name, key, round(v["cut"], 3), v["rates"])
    print({k: {a: round(b, 2) for a, b in v.items()} for k, v in moved(tables).items()})
    print(fixed)
