"""Tutorial 16.1: put leaks into the desert and count how many come back."""

import json

import numpy as np
from grounds import HERE, HUNT, look
from hunt import RATES, Scene, crossing, finds, line_for
from published import as_shape, beside, shapes
from radtrax.slab import NBLookup, inject_plume
from scipy.optimize import minimize
from scipy.special import expit
from trials import ask, half, layouts

from geobench.tutorials.settings import read_settings


CONFIG = read_settings(__file__)
WIND, TEN = HUNT["leaks"]["wind"], CONFIG["line"]


def plain(pictures, ln):
    return np.maximum(pictures[0], 0)


def table_of(scene):
    """radtrax's table from gas to light for a scene, in ppm m in place of mol m-2."""
    return NBLookup(
        np.r_[0, scene.gas],
        np.vstack([np.ones(scene.bands), np.exp(scene.kept)]).T,
        tuple(f"{v:.0f}" for v in scene.nm),
    )


def curve(rates, hits):
    """A logistic curve in ln(rate) through the leaks found, by maximum likelihood:
    the leak found half of the time, and how steep."""
    x = np.broadcast_to(np.log(rates), hits.shape)

    def unlikely(p):
        q = np.clip(expit((x - p[0]) / np.exp(p[1])), 1e-9, 1 - 1e-9)
        return -np.where(hits, np.log(q), np.log1p(-q)).mean()

    best = minimize(unlikely, [np.log(300), np.log(0.3)], method="Nelder-Mead").x
    return float(np.exp(best[0])), float(np.exp(best[1]))


def crop(map_, at, box):
    """A piece of a map around a pixel, moved where the scene ends."""
    r, c = (
        int(np.clip(a - b // 2, 0, n - b))
        for a, b, n in zip(at, box, map_.shape, strict=True)
    )
    return map_[r : r + box[0], c : c + box[1]], (r, c)


if __name__ == "__main__":
    s = Scene("desert")
    light = np.exp(s.ln)
    table = table_of(s)
    empty, noise = look(s.ln, s)
    clean = s.clean
    lines = {f: line_for(empty[0], clean, f) for f in CONFIG["falses"]}

    # one leak, step by step
    show = CONFIG["shown"]
    some = layouts(s, "ragged", 1, show["seed"])[0]
    middles = [np.argwhere(some.names == k + 1).mean(0) for k in range(some.count)]
    mine = int(np.argmin([np.hypot(*(m - show["at"])) for m in middles])) + 1
    gas = np.where(some.names == mine, some.gas, 0)
    at = np.argwhere(gas == gas.max())[0]
    middle = middles[mine - 1].astype(int)
    views, kept = {}, None
    for rate in show["rates"]:
        put = inject_plume(light, rate * gas, table, band_axis=-1)
        map_ = look(np.log(put), s)[0][0]
        views[str(rate)] = dict(
            map=crop(map_, middle, show["box"])[0].round(2).tolist(),
            found=bool((finds(map_, lines[TEN], clean)[0] & (gas > 0)).any()),
            above=int(((map_ > lines[TEN]) & (gas > 0)).sum()),
            most=float(rate * gas.max()),
            read=float((map_ * noise)[gas > 0].sum() / (rate * gas).sum()),
            plus=float(((map_ - empty[0]) * noise)[gas > 0].sum() / (rate * gas).sum()),
            dimmer=(put[tuple(at)] / light[tuple(at)]).tolist(),
        )
        own = np.exp(s.ln + s.darker(rate * gas))
        gap = float(np.abs(own / put - 1).max())
        if gap > CONFIG["gap"]:
            raise ValueError(f"two ways to put the gas in differ by {gap}")
    band = int(np.argmin(s.darker(np.array([1000.0]))[0]))
    before = crop(empty[0], middle, show["box"])[0]
    ground = crop(s.light[..., band], middle, show["box"])[0]
    shape = crop(gas, middle, show["box"])[0] / gas.max()

    # the leaks: smooth ones, ragged ones, and the shapes of published plumes
    real = shapes(CONFIG["shapes"])
    forms = {
        "smooth": "smooth",
        "ragged": "ragged",
        "published": as_shape(real, s, WIND),
        # only the shapes from this scene, whose map has the least noise
        "from here": as_shape([r for r in real if r["scene"] == "desert"], s, WIND),
    }
    hits, out, where = {}, {}, {}
    for name, form in forms.items():
        put = layouts(s, form, CONFIG["layouts"])
        got = ask(s, {"filter": plain}, put, CONFIG["falses"])["filter"]
        hits[name] = {f: got[f]["hits"] for f in got}
        place = [
            (empty[2][one.names == k + 1]).mean()
            for one in put
            for k in range(one.count)
        ]
        where[name] = np.array(place)
        out[name] = {
            str(f): half(h) | dict(count=len(h), curve=curve(RATES, h))
            for f, h in hits[name].items()
        }

    # how many leaks make a good curve
    h, rng = hits["ragged"][TEN], np.random.default_rng(CONFIG["redraws"])
    counts = [
        np.quantile(
            [
                crossing(RATES, h[rng.integers(0, len(h), n)].mean(0))
                for _ in range(CONFIG["repeats"])
            ],
            [0.1, 0.5, 0.9],
        ).tolist()
        for n in CONFIG["counts"]
    ]

    # the short cut: the gas goes onto the map, and the filter never sees it
    put = layouts(s, "ragged", CONFIG["quick"])
    old = finds(empty[0], lines[TEN], clean)[0]
    quick = np.zeros((sum(p.count for p in put), len(RATES)), bool)
    reads, first = [], 0
    for one in put:
        for k, rate in enumerate(RATES):
            new = finds(empty[0] + rate * one.gas / noise, lines[TEN], clean)[0] & ~old
            who = np.setdiff1d(one.names[new], [0])
            quick[first + who - 1, k] = True
        first += one.count
    for rate in RATES:
        one = put[0]
        after = look(s.ln + s.darker(rate * one.gas), s)[0][0]
        on = one.names > 0
        reads.append(
            float(((after - empty[0]) * noise)[on].sum() / (rate * one.gas[on]).sum())
        )

    # dark, middling and bright ground
    thirds = np.quantile(where["ragged"], [1 / 3, 2 / 3])
    of = np.digitize(where["ragged"], thirds)
    ground_kind = [
        half(h[of == k]) | dict(count=int((of == k).sum())) for k in range(3)
    ]

    # the published plumes themselves
    mask, plumes = beside()
    map_ = empty[0]
    lit = finds(map_, lines[TEN], True)[0]
    rows, columns = np.indices(s.shape)
    checks = []
    for p in plumes:
        close = np.hypot(rows - p["row"], columns - p["column"]) < CONFIG["near"]
        alike = p["rate"] * WIND / p["wind"]  # the same gas in the wind of the trials
        checks.append(
            p
            | dict(
                alike=alike,
                chance={
                    n: float(expit((np.log(alike) - np.log(a)) / b))
                    for n in ("ragged", "published")
                    for a, b in [out[n][str(TEN)]["curve"]]
                },
                found=bool((lit & close).any()),
            )
        )

    # which one is real?
    quiz, rng = [], np.random.default_rng(CONFIG["quiz"]["seed"])
    side = CONFIG["quiz"]["side"]
    for name in CONFIG["quiz"]["real"]:
        p = next(p for p in plumes if p["name"] == name)
        own = next(r for r in real if r["scene"] == "desert" and name in r["names"])
        patch, _ = crop(map_, (p["row"], p["column"] + 12), (side, side))
        one = layouts(s, "ragged", 1, int(rng.integers(1000)))[0]
        after = look(s.ln + s.darker(own["per_wind"] * WIND * one.gas), s)[0][0]
        k = int(rng.integers(one.count)) + 1
        fake, _ = crop(
            after, np.argwhere(one.names == k).mean(0).astype(int), (side, side)
        )
        quiz.append(
            dict(
                name=name,
                rate=own["per_wind"] * WIND,
                real=patch.round(2).tolist(),
                fake=fake.round(2).tolist(),
            )
        )

    (HERE / "fits").mkdir(exist_ok=True)
    values = dict(
        clean=int(clean.sum()),
        square=s.square,
        bands=s.bands,
        nm=s.nm.tolist(),
        band=float(s.nm[band]),
        noise=noise,
        unit=s.unit,
        size=s.size,
        wind=WIND,
        rates=RATES.tolist(),
        lines={str(f): z for f, z in lines.items()},
        views=views,
        before=before.round(2).tolist(),
        ground=ground.round(3).tolist(),
        shape=shape.round(3).tolist(),
        forms=out,
        counts=dict(n=CONFIG["counts"], spread=counts),
        quick=half(quick) | dict(reads=reads),
        proper=half(np.concatenate([hits["ragged"][TEN][: len(quick)]])),
        ground_kind=ground_kind,
        checks=checks,
        pieces=[{k: v for k, v in r.items() if k != "gas"} for r in real],
        quiz=quiz,
    )
    (HERE / "fits/implant.json").write_text(json.dumps(values, allow_nan=False))
