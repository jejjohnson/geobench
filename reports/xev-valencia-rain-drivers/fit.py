"""Is the rain of València set off by the rain before, by the season, or by a low? Six rates fitted to 40 years and scored on the 35 after, what each one says on four kinds of days, and what a longer memory takes from the season. Writes `fits/fit.json`.

pixi run dvc repro reports/xev-valencia-rain-drivers/dvc.yaml:fit
"""

import json
from itertools import pairwise, product

import numpy as np
from rain import (
    BACKGROUNDS,
    CONFIG as KEPT,
    HERE,
    closeness,
    daily_rain,
    design,
    fit,
    lows,
    make,
    score,
    split,
    triple,
)

from geobench.tutorials.settings import read_settings


CONFIG = read_settings(__file__)


def steps(first, last, step):
    return np.arange(first, last + step / 2, step)


def best_place(rows, days, wet, seen):
    """Where a low has to be to bring rain: the place and the width that explain the seen years best, without children."""
    tried, places = [], CONFIG["places"]
    for lat, lon, width in product(
        steps(*places["lat"]), steps(*places["lon"]), places["width"]
    ):
        x = design("low", days, closeness(rows, days, lat, lon, width))
        found = fit("low", x, wet, seen, children=False)
        tried.append((score(found, x, wet, seen), float(lat), float(lon), width))
    tried.sort(reverse=True)
    return dict(zip(("score", "lat", "lon", "width"), tried[0], strict=True))


def look(made, seen):
    """What a record is like: wet days, wet days right after a wet one, and the busiest week."""
    made = made & seen[:, None]
    week = CONFIG["week"]
    sums = np.cumsum(np.pad(made, ((1, 0), (0, 0))).astype(np.int32), 0)
    return dict(
        wet=made.sum(0),
        after=(made[1:] & made[:-1]).sum(0),
        week=(sums[week:] - sums[:-week]).max(0),
    )


def chances_map(rows, days, wet, seen):
    """For each box of the map: on how many days it had a low, and the share of them that were wet."""
    b, out = CONFIG["boxes"], []
    which = dict(zip(days[seen], wet[seen], strict=True))
    rows = rows[rows.day.isin(days[seen])]
    south, west = rows.lat // b["lat"] * b["lat"], rows.lon // b["lon"] * b["lon"]
    for (lat, lon), group in rows.groupby([south, west]):
        came = [which[d] for d in group.day.unique()]
        if len(came) >= b["least"]:
            out.append([float(lat), float(lon), len(came), float(np.mean(came))])
    return out


if __name__ == "__main__":
    rng, rain, rows = np.random.default_rng(CONFIG["seed"]), daily_rain(), lows()
    days, there = rain.index, rain.notna().to_numpy()
    wet = rain.fillna(0).to_numpy() >= KEPT["wet"]
    late = np.asarray(days.year >= KEPT["hidden_from"])
    place = best_place(rows, days, wet, there & ~late)
    print(place, flush=True)
    near = closeness(rows, days, place["lat"], place["lon"], place["width"])
    close, before = near > CONFIG["near"], np.append(False, wet[:-1])
    kinds = {
        f"{'low' if a else 'none'}, {'wet' if b else 'dry'}": (close == a)
        & (before == b)
        & there
        for a in (False, True)
        for b in (False, True)
    }

    models, xs = {}, {b: design(b, days, near) for b in BACKGROUNDS}
    for background, children in product(BACKGROUNDS, (False, True)):
        x = xs[background]
        early = fit(background, x, wet, there & ~late, children)
        whole = fit(background, x, wet, there, children)
        ground, lift = split(whole, x, wet)
        said = -np.expm1(-(ground + lift))
        betas, ratios = whole.draws(CONFIG["draws"], rng)
        n, r = whole.numbers
        models[f"{background}{'+children' if children else ''}"] = dict(
            hidden=score(early, x, wet, there & late),
            seen=score(early, x, wet, there & ~late),
            peak=whole.peak.tolist(),
            children=triple(ratios[:, 0]) if children else None,
            delay=triple(1 / (1 - ratios[:, 1])) if children else None,
            low=triple(np.exp(betas[:, -1])) if background == "low" else None,
            lifted=float(lift[there].sum() / (ground + lift)[there].sum()),
            said={k: float(said[v].mean()) for k, v in kinds.items()},
            made={
                k: triple(v)
                for k, v in look(make(whole, x, CONFIG["copies"], rng), there).items()
            },
        )
        print(
            background,
            children,
            models[f"{background}{'+children' if children else ''}"],
            flush=True,
        )

    memory = {}
    for background in BACKGROUNDS:
        x = xs[background]
        alone = score(fit(background, x, wet, there, False), x, wet, there)
        memory[background] = []
        for delay in CONFIG["delays"]:
            found = fit(background, x, wet, there, stay=1 - 1 / delay)
            n = found.draws(CONFIG["draws"], rng)[1][:, 0]
            gain = score(found, x, wet, there) - alone
            memory[background].append(dict(delay=delay, children=triple(n), gain=gain))
        print(background, memory[background], flush=True)

    # what the best rate says as a low comes closer to the place, against what came
    said = -np.expm1(-sum(split(fit("low", xs["low"], wet, there), xs["low"], wet)))
    bins = [
        ((near > a) & (near <= b) & there, a, b) for a, b in pairwise(CONFIG["closer"])
    ]
    closer = [
        dict(
            above=a,
            to=b,
            days=int(v.sum()),
            came=float(wet[v].mean()),
            said=float(said[v].mean()),
        )
        for v, a, b in bins
    ]

    # the parts of the best rate: the season alone, what the lows add, and the children
    x, peak = xs["low"], np.array(models["low+children"]["peak"])
    calm = np.exp(x[:, :-1] @ peak[: x.shape[1] - 1])
    whole = fit("low", x, wet, there)
    ground, lift = split(whole, x, wet)
    total = (ground + lift)[there].sum()
    shares = dict(season=calm, low=ground - calm, children=lift)
    out = dict(
        place=place,
        days=int(there.sum()),
        wet=int(wet.sum()),
        hidden=int(wet[late].sum()),
        close=int((close & there).sum()),
        kinds={
            k: dict(days=int(v.sum()), came=float(wet[v].mean()))
            for k, v in kinds.items()
        },
        closer=closer,
        models=models,
        memory=memory,
        shares={k: float(v[there].sum() / total) for k, v in shares.items()},
        record={k: int(v[0]) for k, v in look(wet[:, None], there).items()},
        map=chances_map(rows, days, wet, there),
        daily={k: v.tolist() for k, v in shares.items()},
    )
    print(
        {
            k: out[k]
            for k in (
                "days",
                "wet",
                "hidden",
                "close",
                "kinds",
                "closer",
                "shares",
                "record",
            )
        }
    )
    (HERE / "fits/fit.json").write_text(json.dumps(out))
