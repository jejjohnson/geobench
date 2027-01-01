"""Tutorial 11.1: a real leak in three ways, from two bands, two days, or both, and leaks of our own to see what each way gets right."""

import numpy as np
from gas import BANDS, HERE, UNIT, leak, passes, pixels, plant, save, spread, tables
from gas import CONFIG as SHARED
from radtrax.retrieval.mbmp import (
    background_mask,
    mbmp_signal,
    mbsp_signal,
    sbmp_signal,
)

from geobench.tutorials.settings import read_settings


CONFIG = read_settings(__file__)
WAYS = ("MBSP", "SBMP", "MBMP")
B11, B12 = BANDS.index("B11"), BANDS.index("B12")


def signals(day, reference, mask=None):
    """The three signals, from the bands of a day and of its reference, (bands, rows, columns) each."""
    (e, t), (e0, t0) = day[[B11, B12]], reference[[B11, B12]]
    found = (
        mbsp_signal(e, t, mask=mask),
        sbmp_signal(t, t0, mask=mask),
        mbmp_signal(e, t, e0, t0, mask=mask),
    )
    return {way: np.asarray(s) for way, s in zip(WAYS, found, strict=True)}


def gas(signal, way, table, path):
    """The gas that explains a signal, ppm m."""
    return np.asarray(table["one" if way == "SBMP" else "two"].invert(signal, path))


def look(day, reference, table, path):
    """All three, with scale factors from the pixels that a first look finds empty."""
    first = gas(signals(day, reference)["MBMP"], "MBMP", table, path)
    mask = np.asarray(background_mask(first, **SHARED["background"]))
    return signals(day, reference, mask), mask


def straight(signal, way, table, path):
    """The same by a straight line, the slope of the curve at its start."""
    small = SHARED["plumes"]["least"]
    return signal / float(table["one" if way == "SBMP" else "two"](small, path)) * small


def crop(picture, half, middle=None):
    """A square of a picture around its middle."""
    n = picture.shape[-1] // 2
    return picture[..., n - half : n + half, n - half : n + half]


def planted(light, days, table):
    """Leaks of a known size on days without gas: the mass that each way reads, over the truth."""
    where = [i for i, d in enumerate(days) if d["day"] in CONFIG["closed"]]
    tries, side = CONFIG["tries"], light.shape[-1]
    rows = {
        rate: {way: [] for way in WAYS} | {f"{way} straight": [] for way in WAYS}
        for rate in CONFIG["rates"]
    }
    rng = np.random.default_rng(tries["seed"])
    for _ in range(tries["count"]):
        day, reference = rng.choice(where, 2, replace=False)
        place = rng.uniform(tries["margin"], side - tries["margin"], 2)
        unit = leak((side, side), 1.0, CONFIG["wind"], rng.uniform(0, 360), place)
        t, path = table[days[day]["craft"]], days[day]["path"]
        for rate, row in rows.items():
            seen = light[day].copy()
            seen[B11], seen[B12] = plant(seen[B11], seen[B12], rate * unit, t, path)
            truth = pixels(rate * unit)
            on = truth > CONFIG["floor"]
            for way, s in look(seen, light[reference], t, path)[0].items():
                row[way].append(gas(s, way, t, path)[on].sum() / truth[on].sum())
                row[f"{way} straight"].append(
                    straight(s, way, t, path)[on].sum() / truth[on].sum()
                )
    return {
        str(int(rate)): {
            way: np.quantile(v, [0.16, 0.5, 0.84]).tolist() for way, v in row.items()
        }
        for rate, row in rows.items()
    }


if __name__ == "__main__":
    light, days = passes("desert")
    table = tables()
    names = [d["day"] for d in days]
    day, reference = names.index(CONFIG["day"]), names.index(CONFIG["reference"])
    t, path = table[days[day]["craft"]], days[day]["path"]
    s, mask = look(light[day], light[reference], t, path)
    half = CONFIG["crop"]
    air = (
        CONFIG["published"]["air"] * CONFIG["molar_mass"] / UNIT
    )  # the air's methane, ppm m
    ways, maps = {}, {}
    for way in WAYS:
        g = gas(s[way], way, t, path)
        near = crop(g, half)
        ways[way] = dict(
            signal=spread(s[way], mask),
            noise=float(g[mask].std()),
            share=float(g[mask].std() / air),
            published=CONFIG["published"][way],
            peak=float(near.max()),
        )
        maps[way] = near
    best = np.unravel_index(maps["MBMP"].argmax(), maps["MBMP"].shape)
    maps |= {
        name: crop(light[i, b], half)
        for name, i, b in (
            ("B11", day, B11),
            ("B12", day, B12),
            ("B11 before", reference, B11),
            ("B12 before", reference, B12),
        )
    }

    x = np.geomspace(*CONFIG["curve"][:2], CONFIG["curve"][2])
    curves = {k: np.asarray(t[k](x, path)).tolist() for k in ("one", "two")}
    slopes = {k: float(t[k](x[0], path) / x[0]) for k in curves}

    season = CONFIG["season"]
    shown, looks = [], []
    for i, d in enumerate(days):
        r = names.index(season["references"][d["craft"]])
        if d["day"] < season["from"] or i == r:
            continue
        found, empty = look(light[i], light[r], table[d["craft"]], d["path"])
        noise = spread(found["MBMP"], empty)
        if noise < season["clean"]:
            shown.append(dict(day=d["day"], craft=d["craft"], noise=noise))
            looks.append(
                crop(
                    gas(found["MBMP"], "MBMP", table[d["craft"]], d["path"]),
                    season["half"],
                )
            )
    print(len(shown), "clear days of", sum(n >= season["from"] for n in names))
    # the smear beside the plume: gas would come and go with the wind, changed ground would stay
    arm, edge = CONFIG["arm"], half - season["half"]
    rows, columns = (slice(a - edge, b - edge) for a, b in (arm["rows"], arm["columns"]))
    smear = [
        float(g[rows, columns].mean())
        for d, g in zip(shown, looks, strict=True)
        if max(season["references"].values()) < d["day"] <= arm["until"]
    ]
    print("the smear", np.quantile(smear, [0, 0.16, 0.5, 0.84, 1]).round())
    (HERE / "fits").mkdir(exist_ok=True)
    np.savez_compressed(
        HERE / "fits/two_bands.npz",
        season=np.array(looks[:: season["every"]], "float32"),
        **{k: v.astype("float32") for k, v in maps.items()},
    )
    save(
        "two_bands",
        dict(
            path=path,
            air=air,
            ways=ways,
            unit=UNIT,
            axis=x.tolist(),
            curves=curves,
            slopes=slopes,
            best=dict(
                row=int(best[0]),
                column=int(best[1]),
                gas=float(maps["MBMP"][best]),
                dark=float(1 - np.exp(-crop(s["SBMP"], half)[best])),
            ),
            ground=dict(
                bright=spread(light[day, B12], mask) / float(light[day, B12].mean()),
                ratio=ways["MBSP"]["signal"],
            ),
            planted=planted(light, days, table),
            season=shown[:: season["every"]],
            clear=len(shown),
            smear=smear,
        ),
    )
