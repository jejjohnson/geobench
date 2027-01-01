"""Tutorial 11.2: which day to compare with, what the scale factor listens to, and the leaks that a year of fields fakes."""

import numpy as np
from fit_two_bands import B11, B12, crop, gas, look, signals
from fit_two_bands import CONFIG as BEFORE
from gas import (
    BANDS,
    HERE,
    UNIT,
    leak,
    number,
    passes,
    pixels,
    plant,
    save,
    spread,
    tables,
)
from gas import CONFIG as SHARED
from scipy.ndimage import label, uniform_filter
from scipy.signal import fftconvolve
from scipy.stats import spearmanr

from geobench.tutorials.settings import read_settings


CONFIG = read_settings(__file__)
RED, NEAR = BANDS.index("B04"), BANDS.index("B8A")


def ratio(light):
    """The logarithm of band 11 over band 12, (…, rows, columns)."""
    return np.log(light[..., B11, :, :] / light[..., B12, :, :])


def against(log_ratio, before):
    """The signal of two bands on two days, with the scale factor that puts the middle pixel at zero."""
    s = log_ratio - before
    return s - np.median(s)


def shapes():
    """How a leak of 1 kg/h would lie on the picture, for some directions of the wind, with the window it is looked for in."""
    look_for, out = CONFIG["search"], []
    half = look_for["half"]
    for k in range(look_for["directions"]):
        one = pixels(
            leak(
                (2 * half, 2 * half),
                1.0,
                look_for["wind"],
                360 * k / look_for["directions"],
                (half, half),
            )
        )
        window = one > look_for["share"] * one.max()
        # against the mean of its window, so that a wide bright field isn't a leak
        flat = np.where(window, one - one[window].mean(), 0.0)
        out.append(flat / (flat**2).sum())
    return out


def largest(signal, plumes, table, path):
    """The largest leak that a picture without one seems to hold, kg/h: the best fit of a plume at every place, for every
    direction. The signal of a faint plume grows in a straight line with the gas."""
    small = SHARED["plumes"]["least"]
    slope = float(table["two"](small, path)) / small
    return (
        max(
            float(fftconvolve(signal, p[::-1, ::-1], mode="valid").max())
            for p in plumes
        )
        / slope
    )


def every_pair(light, days, which, table, plumes):
    """For each pair of days: how far apart, the scatter of a pixel in ppm m, and the largest leak that isn't there."""
    logs, rows = ratio(light), []
    for i in which:
        t, path = table[days[i]["craft"]], days[i]["path"]
        for r in which:
            if i != r:
                s = against(logs[i], logs[r])
                lag = abs(number(days[i]["day"]) - number(days[r]["day"]))
                fake = (
                    largest(s, plumes, t, path)
                    if lag <= CONFIG["search"]["until"]
                    else None
                )
                rows.append((lag, spread(gas(s, "MBMP", t, path)), fake))
    return rows


def grouped(rows):
    """The pairs by how far apart they are."""
    edges, out = CONFIG["lags"], []
    for low, high in zip(edges[:-1], edges[1:], strict=True):
        part = [r for r in rows if low < r[0] <= high]
        if not part:
            continue
        fakes = [r[2] for r in part if r[2] is not None]
        out.append(
            dict(
                days=[low, high],
                pairs=len(part),
                noise=np.quantile([r[1] for r in part], [0.16, 0.5, 0.84]).tolist(),
                fake=np.quantile(fakes, [0.16, 0.5, 0.84]).tolist()
                if len(fakes) == len(part)
                else None,
            )
        )
    return out


def alone(light, days, which, table):
    """The scatter of a pixel in ppm m without any reference: two bands on one day."""
    logs = ratio(light)
    return float(
        np.median(
            [
                spread(
                    gas(
                        against(logs[i], 0.0),
                        "MBSP",
                        table[days[i]["craft"]],
                        days[i]["path"],
                    )
                )
                for i in which
            ]
        )
    )


def frames(light, days, table):
    """A leak in smaller and smaller frames: the share of its mass that is read, with scale factors from every pixel or from the empty ones."""
    f = CONFIG["frame"]
    names = [d["day"] for d in days]
    i, r = names.index(f["day"]), names.index(f["reference"])
    t, path, out = table[days[i]["craft"]], days[i]["path"], {}
    for rate in f["rates"]:
        column = leak(light.shape[-2:], rate, f["wind"], f["toward"], f["source"])
        seen = light[i].copy()
        seen[B11], seen[B12] = plant(seen[B11], seen[B12], column, t, path)
        rows = []
        for half in f["halves"]:
            truth, a, b = (
                crop(pixels(column), half),
                crop(seen, half),
                crop(light[r], half),
            )
            on = truth > BEFORE["floor"]
            read = lambda s: float(
                gas(s["MBMP"], "MBMP", t, path)[on].sum() / truth[on].sum()
            )
            rows.append(
                dict(
                    side=2 * half * SHARED["pixel"],
                    covered=float(on.mean()),
                    every=read(signals(a, b)),
                    empty=read(look(a, b, t, path)[0]),
                )
            )
        out[str(int(rate))] = rows
    return out


def neighbours(days, which):
    """Each day with the one before it, if that isn't long ago."""
    return [
        (b, a)
        for a, b in zip(which[:-1], which[1:], strict=True)
        if number(days[b]["day"]) - number(days[a]["day"]) <= CONFIG["soon"]
    ]


def factors(light, days, which):
    """How far the middle pixel is from zero when the scale factor is fitted through the origin, and the scatter."""
    found = [signals(light[i], light[r])["MBMP"] for i, r in neighbours(days, which)]
    return dict(
        off=[float(np.median(s)) for s in found], scatter=[spread(s) for s in found]
    )


def others(light, days, which):
    """What is left if only pixels count where the other bands stayed the same, or if the change in them is fitted and taken off."""
    logs, kept, left, fitted, every, leaves = ratio(light), {}, {}, [], [], []
    for i, r in neighbours(days, which):
        s = against(logs[i], logs[r])
        change = np.log(light[i] / light[r])
        green, bright = change[NEAR] - change[RED], change[B11]
        leaves.append(float(spearmanr(green.ravel(), s.ravel()).statistic))
        green, bright = abs(green - np.median(green)), abs(bright - np.median(bright))
        for limit in CONFIG["others"]:
            same = (green < limit) & (bright < limit)
            kept.setdefault(limit, []).append(same.mean())
            left.setdefault(limit, []).append(spread(s, same))
        table = np.stack(
            [*(change[b].ravel() for b in (RED, NEAR, B11)), np.ones(s.size)], 1
        )
        fitted.append(spread(s.ravel() - table @ np.linalg.lstsq(table, s.ravel())[0]))
        every.append(spread(s))
    return dict(
        greener=float(np.median(leaves)),
        every=float(np.median(every)),
        fitted=float(np.median(fitted)),
        same=[
            dict(
                limit=k, kept=float(np.median(kept[k])), left=float(np.median(left[k]))
            )
            for k in kept
        ],
    )


def between(light, days, which, table):
    """The scatter with the day before, with the day after, and with a line drawn between the two, ppm m."""
    logs, rows = ratio(light), []
    for a, i, b in zip(which[:-2], which[1:-1], which[2:], strict=True):
        early, late = (
            abs(number(days[i]["day"]) - number(days[k]["day"])) for k in (a, b)
        )
        if max(early, late) > CONFIG["soon"]:
            continue
        mix = (late * logs[a] + early * logs[b]) / (early + late)
        t, path = table[days[i]["craft"]], days[i]["path"]
        rows.append(
            [
                spread(gas(against(logs[i], x), "MBMP", t, path))
                for x in (logs[a], logs[b], mix)
            ]
        )
    return dict(
        days=len(rows),
        before=float(np.median([r[0] for r in rows])),
        after=float(np.median([r[1] for r in rows])),
        both=float(np.median([r[2] for r in rows])),
        wins=int(sum(r[2] < min(r[:2]) for r in rows)),
    )


def averages(light, days, which, table):
    """The scatter in the desert against the mean of several reference days, ppm m."""
    a, logs, out = CONFIG["averages"], ratio(light), []
    rng = np.random.default_rng(a["seed"])
    for count in a["counts"]:
        found = []
        for i in which:
            for _ in range(a["draws"]):
                r = rng.choice([k for k in which if k != i], count, replace=False)
                found.append(
                    spread(
                        gas(
                            against(logs[i], logs[r].mean(0)),
                            "MBMP",
                            table[days[i]["craft"]],
                            days[i]["path"],
                        )
                    )
                )
        out.append([count, float(np.median(found))])
    return out


def ghosts(light, days, table):
    """The plume of 20 November against days on which it was already leaking."""
    g, logs = CONFIG["ghosts"], ratio(light)
    names = [d["day"] for d in days]
    i, clean = names.index(BEFORE["day"]), names.index(BEFORE["reference"])
    t, path = table[days[i]["craft"]], days[i]["path"]
    read = lambda s: gas(s, "MBMP", t, path)
    first = read(against(logs[i], logs[clean]))
    parts, _ = label(uniform_filter(first, g["smooth"]) > g["bound"])
    middle = crop(parts, BEFORE["crop"])
    plume = parts == np.bincount(middle[middle > 0]).argmax()
    mass = lambda s: float(read(s)[plume].sum() * UNIT * SHARED["pixel"] ** 2)
    late = [
        k
        for k, d in enumerate(days)
        if BEFORE["day"] != d["day"]
        and min(BEFORE["season"]["references"].values()) < d["day"] <= g["until"]
        and d["day"] not in BEFORE["season"]["references"].values()
        and spread(against(logs[k], logs[clean])) < BEFORE["season"]["clean"]
    ]
    each = [
        dict(day=days[k]["day"], mass=mass(against(logs[i], logs[k]))) for k in late
    ]
    near = sorted(
        late, key=lambda k: abs(number(days[k]["day"]) - number(BEFORE["day"]))
    )[: g["many"]]
    level = logs - np.median(logs, axis=(1, 2), keepdims=True)
    middle_of_many = np.median(level[near], axis=0)
    maps = {
        d: crop(read(against(logs[i], logs[names.index(d)])), g["crop"])
        for d in g["shown"]
    }
    maps["many"] = crop(read(against(logs[i], middle_of_many)), g["crop"])
    return dict(
        pixels=int(plume.sum()),
        clean=mass(against(logs[i], logs[clean])),
        each=each,
        many=mass(against(logs[i], middle_of_many)),
        noise=[
            spread(read(against(logs[i], x)), ~plume)
            for x in (logs[clean], middle_of_many)
        ],
    ), maps


def flare(light, days, pairs, which):
    """The largest leak that isn't there in the desert, by the part that the day with a small flare plays, kg/h."""
    hot = next(i for i in which if days[i]["day"] == CONFIG["flare"])
    ways = [(i, r) for i in which for r in which if i != r]  # as `every_pair` goes
    part = {
        "without": [
            p[2] for (i, r), p in zip(ways, pairs, strict=True) if hot not in (i, r)
        ],
        "as the reference": [
            p[2] for (i, r), p in zip(ways, pairs, strict=True) if r == hot
        ],
    }
    return dict(
        {
            k: np.quantile(v, [0.0, 0.16, 0.5, 0.84, 1.0]).tolist()
            for k, v in part.items()
        },
        brightest={BANDS[b]: float(light[hot, b].max()) for b in range(len(BANDS))},
    )


def flame(light, days):
    """The brightest pixel near the source in band 12, on each day of the last weeks."""
    near = crop(light[:, B12], CONFIG["beside"]).max((1, 2))
    return [
        [d["day"], float(v)]
        for d, v in zip(days, near, strict=True)
        if d["day"] >= CONFIG["last_weeks"]
    ]


if __name__ == "__main__":
    table, plumes = tables(), shapes()
    desert, dry = passes("desert")
    farm, wet = passes("farmland")
    closed = [i for i, d in enumerate(dry) if d["day"] in BEFORE["closed"]]
    clear = [i for i, d in enumerate(wet) if d["day"][4:] in CONFIG["clear"]]
    pairs = {
        "desert": every_pair(desert, dry, closed, table, plumes),
        "fields": every_pair(farm, wet, clear, table, plumes),
    }
    # every clear day of the leak: its plume is a few pixels, and doesn't move the scatter
    first = desert[[d["day"] for d in dry].index(BEFORE["reference"])]
    leaking = [
        i
        for i in range(len(dry))
        if spread(against(ratio(desert[i]), ratio(first))) < BEFORE["season"]["clean"]
    ]
    logs = ratio(desert)
    long = [
        (
            abs(number(dry[i]["day"]) - number(dry[r]["day"])),
            spread(
                gas(
                    against(logs[i], logs[r]),
                    "MBMP",
                    table[dry[i]["craft"]],
                    dry[i]["path"],
                )
            ),
            None,
        )
        for i in leaking[:: CONFIG["every"]]
        for r in leaking
        if i != r
    ]
    haunted, maps = ghosts(desert, dry, table)
    f = CONFIG["fields"]
    shown = [i for i in clear if f["from"] <= wet[i]["day"][4:] <= f["to"]]
    greens = np.log(farm[:, NEAR] / farm[:, RED])
    (HERE / "fits").mkdir(exist_ok=True)
    np.savez_compressed(
        HERE / "fits/reference_day.npz",
        fields=crop(ratio(farm)[shown], f["crop"]).astype("float32"),
        green=crop(greens[shown], f["crop"]).astype("float32"),
        **{k: v.astype("float32") for k, v in maps.items()},
    )
    save(
        "reference_day",
        dict(
            groups={"desert": grouped(long), "fields": grouped(pairs["fields"])},
            flare=flare(desert, dry, pairs["desert"], closed),
            flame=flame(desert, dry),
            points={
                "fields": [p[:2] for p in pairs["fields"]],
                "desert": [p[:2] for p in long[:: CONFIG["dots"]]],
            },
            alone={
                "desert": alone(desert, dry, closed, table),
                "fields": alone(farm, wet, clear, table),
            },
            frames=frames(desert, dry, table),
            factors={
                "desert": factors(desert, dry, closed),
                "fields": factors(farm, wet, clear),
            },
            others=others(farm, wet, clear),
            between=between(farm, wet, clear, table),
            averages=averages(desert, dry, closed, table),
            ghosts=haunted,
            days=[
                dict(day=wet[i]["day"], craft=wet[i]["craft"], path=wet[i]["path"])
                for i in shown
            ],
            axis=(x := np.geomspace(*CONFIG["curve"])).tolist(),
            curves={
                c: np.asarray(
                    table[c]["two"](x, float(np.mean([wet[i]["path"] for i in shown])))
                ).tolist()
                for c in table
            },
        ),
    )
