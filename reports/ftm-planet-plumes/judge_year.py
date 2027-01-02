"""The numbers of tutorial 34.2, second half: the second model reads the network's finds of
2021, says why, and is held against the list that people made."""

import warnings

import numpy as np
from clues import GROUPS, NAMES, patch, table
from fit_artefact import CONFIG as FIT, FIELDS, forest, reasons
from fit_scan import CONFIG as SCAN, caught, known
from orbits import HERE, save
from sky import square_of

from geobench.tutorials.settings import read_settings


CONFIG = read_settings(__file__)


if __name__ == "__main__":
    warnings.simplefilter("ignore")  # tiles with an empty field
    c, rng = CONFIG, np.random.default_rng(CONFIG["seed"])
    second = np.load(HERE / "fits/second.npz")
    labels = np.load(HERE / "data/labels_second.npz")
    y = (labels["label"] == "plume").astype(int)
    model = forest().fit(second["clues"], y)
    d = dict(np.load(HERE / "data/finds.npz"))
    finds = {k: v[d["order"]] for k, v in np.load(HERE / "fits/finds.npz").items()}
    first = d["first"].astype(int)
    half = d["gas"].shape[-1] // 2
    if (
        len(first) != len(finds["orbit"])
        or np.abs(finds["spot"] - first - half).max() > half
    ):
        raise ValueError(
            "data/finds.npz belongs to another scan: run cut_year.py finds again"
        )
    d["land"] = np.where(
        np.isfinite(d["surface"]), np.nan_to_num(d["surface"]).astype(int) & 3, np.nan
    )
    x = table({k: d[k] for k in FIELDS})
    said = model.predict_proba(x)[:, 1]
    passed = said > FIT["pass"]
    plumes = known()
    hit = lambda ok: caught(plumes, finds["orbit"][ok], finds["spot"][ok], SCAN["near"])
    before, after = hit(np.ones(len(said), bool)), hit(passed)
    # which finds are on the list
    listed = np.zeros(len(said), bool)
    of = {}
    for o, r, k in plumes[:, [0, 2, 3]]:
        of.setdefault(o, []).append((r, k))
    for k, (o, s) in enumerate(
        zip(finds["orbit"], finds["spot"].astype(int), strict=True)
    ):
        listed[k] = any(
            max(abs(s[0] - r), abs(s[1] - q)) <= SCAN["near"] for r, q in of.get(o, ())
        )
    # the ice sheet of Greenland: nobody has a leak there
    ice = np.all(
        [
            (finds[k] > c["ice"][k][0]) & (finds[k] < c["ice"][k][1])
            for k in ("north", "east")
        ],
        axis=0,
    )
    square = square_of(finds["north"], finds["east"])
    busy = lambda ok: np.sort(np.bincount(square[ok]))[::-1]
    half = lambda n: int((n.cumsum() < n.sum() / 2).sum() + 1)
    bins = np.digitize(said, c["bins"])
    out = dict(
        finds=len(said),
        passed=int(passed.sum()),
        listed=int(listed.sum()),
        kept=dict(listed=passed[listed].mean(), other=passed[~listed].mean()),
        found=dict(before=before.mean(), after=after.mean()),
        ice=dict(
            finds=int(ice.sum()),
            passed=int(passed[ice].sum()),
            listed=int(listed[ice].sum()),
        ),
        by=[
            dict(count=int((bins == b).sum()), listed=listed[bins == b].mean())
            for b in range(len(c["bins"]) + 1)
        ],
        squares=dict(
            before=half(busy(passed | True)),
            after=half(busy(passed)),
            dropped=half(busy(~passed)),
        ),
    )
    # clear cases to look at: sure plumes that are listed, and sure artefacts that are not
    ground = second["clues"][rng.choice(len(y), c["ground"], replace=False)]
    full = np.isfinite(d["gas"]).mean((1, 2)) > c["full"]
    full &= finds["ppb"] > c["clear"]
    yes = np.flatnonzero(listed & full & (said > c["sure"]))
    no = np.flatnonzero(
        ~listed
        & full
        & (said < 1 - c["sure"])
        & (x[:, NAMES.index("step_misfit")] > c["step"])
    )
    chosen = np.concatenate(
        [
            rng.choice(yes, c["shown"], replace=False),
            rng.choice(no, c["shown"], replace=False),
        ]
    )
    usual, why = reasons(model, x[chosen], ground)
    out["usual"] = usual[0]
    out["shown"] = [
        dict(
            said=said[k],
            why=dict(zip(GROUPS, w, strict=True)),
            latitude=finds["north"][k],
            longitude=finds["east"][k],
            orbit=int(finds["orbit"][k]),
            clues=dict(zip(NAMES, x[k], strict=True)),
        )
        for k, w in zip(chosen, why, strict=True)
    ]
    save("judged", out)
    np.savez_compressed(
        HERE / "fits/judged.npz",
        said=said.astype("f4"),
        listed=listed,
        north=finds["north"],
        east=finds["east"],
        orbit=finds["orbit"],
        spot=finds["spot"],
        **{
            f"shown_{k}": d[k][chosen].astype("f4") for k in ("gas", "misfit", "albedo")
        },
        shown_patch=np.stack([patch(d["gas"][k].astype(float))[1] for k in chosen]),
    )
    print({k: v for k, v in out.items() if k != "shown"})
    for s in out["shown"]:
        print(
            round(s["said"], 2),
            {k: round(v, 2) for k, v in s["why"].items()},
            round(float(s["latitude"]), 1),
            round(float(s["longitude"]), 1),
        )
