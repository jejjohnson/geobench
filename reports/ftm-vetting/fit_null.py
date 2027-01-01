"""Tutorial 18.4, the scene null: copies of some candidates over one scene, and whether
a p-value is honest: for places by lot, and for places that the filter chose.
`python fit_null.py <scene>`"""

import sys

import numpy as np
from candidates import HUNT, TEST, Wide, honest, jax, misfit, null_masks, save
from fit_ratio import zoo
from radtrax import DegenerateInputError

from geobench.tutorials.settings import read_settings


CONFIG = read_settings(__file__)
DEGREE = str(TEST["degree"])


def many(seen, mask, taken, count, seed):
    """Copies of an outline: where each lies, and the misfit there."""
    copies = null_masks(mask, count, key=jax.random.key(seed), exclude=taken[None])
    out = []
    for one in copies:
        try:
            test = seen.quick(one, taken)
        except DegenerateInputError:
            continue
        row, column = np.argwhere(one).mean(0)
        reads = float(seen.z[one].mean())
        out.append([float(row), float(column), misfit(test), reads])
    return out


def nearly(seen, line, taken):
    """Finds of a lower line that aren't candidates: what the filter would have sent us
    next. Nearly all of them are ground, and the filter chose them, as it chose ours."""
    low = CONFIG["nearly"] * line
    masks = [m for m in seen.found(low) if not (m & taken).any()]
    out = []
    for mask in masks[: CONFIG["most"]]:
        try:
            out.append([int(mask.sum()), misfit(seen.quick(mask, taken))])
        except DegenerateInputError:
            continue
    return out


if __name__ == "__main__":
    name = sys.argv[1]
    wide = Wide(name)
    seen = wide.seen()
    line = seen.line()
    found = seen.found(line)
    taken = seen.taken(found)
    shown = {}
    for words, (row, column) in CONFIG["shown"][name].items():
        far = [np.hypot(*(np.argwhere(m) - [row, column]).T).min() for m in found]
        mask = found[int(np.argmin(far))]
        mine = misfit(seen.quick(mask, taken))
        copies = many(seen, mask, taken, CONFIG["copies"], CONFIG["seed"])
        shown[words] = dict(
            at=np.argwhere(mask).mean(0).tolist(),
            pixels=int(mask.sum()),
            misfit=mine,
            copies=copies,
            p=honest(mine, [c[2] for c in copies]),
        )
    chosen = nearly(seen, line, taken)
    rows, _ = zoo(name)
    keep = ("kind", "rate", "name", "pixels", "p", "at")
    table = [
        {k: r[k] for k in keep}
        | dict(
            misfit=r["misfit"][DEGREE],
            chosen=honest(r["misfit"][DEGREE], [c[1] for c in chosen]),
            # The p-value with fewer copies: the smallest it can be is 1 / (copies + 1)
            fewer={
                n: honest(r["misfit"][DEGREE], r["copies"][:n]) for n in CONFIG["fewer"]
            },
        )
        for r in rows["candidates"]
    ]
    save(
        f"null_{name}",
        dict(
            shape=list(wide.shape),
            line=line,
            touch=HUNT["touch"],
            shown=shown,
            chosen=chosen,
            table=table,
            rates=rows["rates"],
        ),
    )
    for kind, rate in {(r["kind"], r["rate"]) for r in table}:
        some = [r for r in table if (r["kind"], r["rate"]) == (kind, rate)]
        print(
            name,
            kind,
            round(rate),
            len(some),
            *(
                (w, np.mean([r[w] <= 0.05 for r in some]).round(2))
                for w in ("p", "chosen")
            ),
        )
    print({w: (v["misfit"], v["p"]) for w, v in shown.items()}, len(chosen))
