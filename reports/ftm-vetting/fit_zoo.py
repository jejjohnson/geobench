"""Every candidate of a scene and its test, `python fit_zoo.py <scene>`: the scene as it
is, and with ragged leaks of four sizes in clean ground. Pages 18.3, 18.4, 18.5 and 18.9
read it."""

import sys

import numpy as np
from candidates import (
    HERE,
    TEST,
    Wide,
    check_quick,
    gain,
    honest,
    is_ours,
    misfit,
    owner,
    save,
)
from hunt import RATES
from trials import layouts

from geobench.tutorials.settings import read_settings


CONFIG = read_settings(__file__)


def kind(mask, wide, names, old):
    """What a candidate is: a leak of ours, gas that somebody published, or a false
    find: one that lies in the clean ground. The rest can't be called either."""
    if names is not None:
        return "leak" if is_ours(mask, names, old) else "unknown"
    if wide.gassy[mask].any():
        return "known"
    return "false" if wide.clean[mask].all() else "unknown"


def judge(seen, rate, gas=None, names=None, old=None):
    """The candidates of one picture, and the ratio spectra of them and their copies."""
    wide = seen.wide
    masks = seen.found(LINE)
    taken = seen.taken(masks)
    rows, spectra = [], []
    for i, mask in enumerate(masks):
        what = kind(mask, wide, names, old)
        if what == "unknown":
            continue
        tests = {d: seen.quick(mask, taken, degree=d) for d in CONFIG["degrees"]}
        mine = tests[TEST["degree"]]
        copies = seen.copies(mask, taken, CONFIG["copies"], CONFIG["seed"] + i)
        middle = np.argwhere(mask).mean(0)
        rows.append(
            dict(
                kind=what,
                rate=float(rate),
                name=owner(mask, wide.plumes),
                leak=int(np.bincount(names[mask]).argmax()) if what == "leak" else None,
                gas=float(gas[mask].mean()) if gas is not None else None,
                at=middle.round(1).tolist(),
                pixels=int(mask.sum()),
                top=float(seen.z[mask].max()),
                mean=float(seen.z[mask].mean()),
                pairs=mine.n_pairs,
                found=float(mine.delta),
                misfit={d: misfit(t) for d, t in tests.items()},
                gain={d: gain(t) for d, t in tests.items()},
                copies=[misfit(c) for c in copies],
                copies_gain=[gain(c) for c in copies],
                p=honest(misfit(mine), [misfit(c) for c in copies]),
            )
        )
        spectra.append(
            (np.asarray(mine.ratio), np.array([np.asarray(c.ratio) for c in copies]))
        )
    return rows, spectra


if __name__ == "__main__":
    wide = Wide(sys.argv[1])
    empty = wide.seen()
    LINE = empty.line()
    found = empty.found(LINE)
    some = [m for m in found if not wide.gassy[m].any()]
    check_quick(empty, some[:: CONFIG["check"]], empty.taken(found))
    rows, spectra = judge(empty, 0.0)
    count, old = 0, np.any(found, axis=0)
    for leaks in layouts(wide.scene, CONFIG["shape"], CONFIG["layouts"]):
        for k in CONFIG["rates"]:
            gas = RATES[k] * leaks.gas
            more = judge(wide.seen(gas), RATES[k], gas, leaks.names, old)
            for row in more[0]:
                row["leak"] += count
            rows, spectra = rows + more[0], spectra + more[1]
        count += leaks.count
    save(
        f"zoo_{wide.name}",
        dict(
            line=LINE,
            noise=empty.noise,
            leaks=count,
            rates=[float(RATES[k]) for k in CONFIG["rates"]],
            candidates=rows,
        ),
    )
    np.savez_compressed(
        HERE / f"fits/zoo_{wide.name}.npz",
        ratio=np.array([r for r, _ in spectra]),
        copies=np.concatenate([c for _, c in spectra]),
        of=np.repeat(np.arange(len(spectra)), [len(c) for _, c in spectra]),
        pairs=np.array([r["pairs"] for r in rows]),
        nm=wide.scene.nm,
        faint=wide.scene.faint,
        grid=wide.grid,
        table=wide.table,
    )
