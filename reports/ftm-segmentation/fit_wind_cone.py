"""Tutorial 17.8: look only downwind of a place that could leak."""

import numpy as np
from fields import one_leak, put
from geoarray import GeoArray
from plumax.geo import WindAdvectionCone
from rasterio.transform import from_origin
from scipy.ndimage import label
from smoothers import smooth
from worlds import begin, crossing, line_for, look, save
from worlds import CONFIG as RULE

from geobench.tutorials.settings import read_settings


CONFIG = read_settings(__file__)
TOUCH = np.ones((3, 3))


def cone(shape, size, source, angle, half):
    """The pixels within `half` degrees of the wind, which blows towards `angle`
    (radians, from the columns to the rows), and at most `far` from the source. It is
    plumax's cone in NumPy, since we ask for some hundred thousand; `operator` checks it."""
    rows, columns = np.indices(shape)
    down, right = (rows - source[0]) * size, (columns - source[1]) * size
    far = np.hypot(down, right)
    along = right * np.cos(angle) + down * np.sin(angle)
    inside = along >= far * np.cos(np.deg2rad(half)) - 1e-9
    return inside & (far <= CONFIG["far"])


def operator(shape, size, source, angle, half):
    """The same with plumax's `WindAdvectionCone`, on a map in metres."""
    ground = GeoArray(
        np.zeros(shape),
        transform=from_origin(0, 0, size, size),
        crs="EPSG:32637",
    )
    return np.asarray(
        WindAdvectionCone(
            source=((source[1] + 0.5) * size, -(source[0] + 0.5) * size),
            wind_u=float(np.cos(angle)),
            wind_v=-float(np.sin(angle)),
            half_angle_deg=half,
            max_distance=CONFIG["far"],
        )(ground)
    ).astype(bool)


def close(shape, source, near):
    rows, columns = np.indices(shape)
    return np.hypot(rows - source[0], columns - source[1]) <= near


def begins(map_, low, source, inside):
    """The piece above `low` inside the cone that begins at the source, its largest
    reading, and its size."""
    here = inside | close(map_.shape, source, CONFIG["near"])
    names, _ = label((map_ > low) & here, TOUCH)
    ids = np.setdiff1d(names[close(map_.shape, source, CONFIG["near"])], [0])
    piece = np.isin(names, ids) & (ids.size > 0)
    if piece.sum() < RULE["touch"]:
        return piece & False, -9.0
    return piece, float(map_[piece].max())


def window(shape, source, reach):
    r, c = (int(round(v)) for v in source)
    return slice(max(r - reach, 0), min(r + reach + 1, shape[0])), slice(max(c - reach, 0), min(c + reach + 1, shape[1]))


if __name__ == "__main__":
    c, (scene, empty, _) = CONFIG, begin("desert")
    rng = np.random.default_rng(c["seed"])
    reach = int(c["far"] / scene.size) + 2
    calm = lambda m: np.where(scene.clean, smooth(m[0], "gaussian", c["width"]), -9)
    still = calm(empty)

    for angle in (0.3, 2.0, 4.0):  # ours is the library's
        both = [f((99, 99), scene.size, (40, 52), angle, c["half"]) for f in (cone, operator)]
        assert (both[0] != both[1]).sum() <= 1

    # 1. places without a leak: how large is the largest reading of what begins there
    spots = []
    while len(spots) < c["empty"]:
        r, q = rng.integers(0, scene.shape[0]), rng.integers(0, scene.shape[1])
        if scene.clean[r, q]:
            spots.append(((r, q), rng.uniform(0, 2 * np.pi)))

    def tops(map_, places, low, half, turn=0.0):
        out, masks = [], []
        for source, angle in places:
            box = window(map_.shape, source, reach)
            at = source[0] - box[0].start, source[1] - box[1].start
            inside = cone(map_[box].shape, scene.size, at, angle + np.deg2rad(turn), half)
            piece, top = begins(map_[box], low, at, inside)
            out.append(top)
            masks.append((box, piece))
        return np.array(out), masks

    lines = {}
    settings = [(c["half"], low) for low in c["lows"]] + [(h, low) for h in (*c["halves"], *c["narrow"]) for low in c["wide"]]
    for half, low in dict.fromkeys(settings):
        t, _ = tops(still, spots, low, half)
        lines[half, low] = {p: max(float(np.quantile(t, 1 - p)), low) for p in c["chances"]}
    whole = line_for(still, scene.clean, RULE["falses"])
    print("lines", {k: {p: round(x, 2) for p, x in v.items()} for k, v in lines.items()}, "whole map", whole)

    # 2. the leaks
    rates = np.geomspace(*c["rates"][:2], c["rates"][2])
    got, turned, plain, worth, kept = {}, {}, [], {}, []
    shown = {}
    for copy in range(c["copies"]):
        angles = []
        def make(rng):
            gas, angle = one_leak(scene, rng)
            angles.append(angle)
            return [(gas, np.array([(gas.shape[0] - 1) / 2] * 2))]
        seeds = np.random.default_rng([c["seed"], copy])
        groups = put(scene, seeds, c["each"], make)
        # `make` also ran for the group that was not placed: recompute from the gas
        places, gas = [], np.zeros(scene.shape)
        names = np.zeros(scene.shape, int)
        for k, ((place, g, source),) in enumerate(groups, 1):
            gas[place] += g
            names[place][g > 0] = k
            rows, columns = np.indices(g.shape)
            dr, dc = rows + place[0].start - source[0], columns + place[1].start - source[1]
            places.append((source, float(np.arctan2((g * dr).sum(), (g * dc).sum()))))
        for j, rate in enumerate(rates):
            maps, noise = look(scene.ln + scene.darker(rate * gas), scene)
            m = calm(maps)
            truth = rate * gas / noise > RULE["seen"]
            parts, _ = label(m > whole, TOUCH)
            size = np.bincount(parts.ravel()); size[0] = 0
            big = size[parts] >= RULE["touch"]
            plain.append([(j, bool((big & (names == k)).any())) for k in range(1, len(places) + 1)])
            for half, low in dict.fromkeys(settings):
                t, masks = tops(m, places, low, half)
                for p in c["chances"]:
                    got.setdefault((half, low, p), {}).setdefault(j, []).extend(t > lines[half, low][p])
                v = worth.setdefault((half, low), {}).setdefault(j, [])
                for k, (box, piece) in enumerate(masks, 1):
                    true = truth[box] & (names[box] == k)
                    v.append((piece & true).sum() / max((piece | true).sum(), 1))
            kept.append((j, (-1) ** copy, m, places))
            if copy == 0 and j in c["shown"]["rates"]:
                for k in c["shown"]["leaks"]:
                    (r, q), angle = places[k]
                    box = window(m.shape, (r, q), c["shown"]["reach"])
                    shown.setdefault(k, {})[j] = dict(
                        map=np.where(scene.clean, smooth(maps[0], "gaussian", c["width"]), 0)[box].round(2).tolist(),
                        truth=(truth & (names == k + 1))[box].astype(int).tolist(),
                        source=[float(r - box[0].start), float(q - box[1].start)],
                        angle=angle,
                    )
    share = lambda d: [float(np.mean(d[j])) for j in range(len(rates))]
    half_of = lambda d: float(crossing(rates, np.array(share(d))))
    # 3. a wrong wind, at each width with the low line that is best with the right one
    lowest = {h: min(c["wide"], key=lambda low: half_of(got[h, low, c["wrong"]])) for h in c["narrow"]}
    print("low lines", lowest)
    for j, side, m, places in kept:
        for half, low in lowest.items():
            for turn in c["turns"]:
                t, _ = tops(m, places, low, half, turn * side)
                turned.setdefault((half, turn), {}).setdefault(j, []).extend(t > lines[half, low][c["wrong"]])
    flat = np.concatenate(plain)
    whole_share = [float(flat[flat[:, 0] == j, 1].mean()) for j in range(len(rates))]
    out = dict(rates=rates.tolist(), whole=dict(share=whole_share, half=float(crossing(rates, np.array(whole_share))), line=whole), rows=[], turned=[], shown=shown, wide=c["wide"])
    print("whole map", np.round(whole_share, 2), round(out["whole"]["half"]))
    for (half, low, p), d in got.items():
        v = worth[half, low]
        out["rows"].append(dict(half_angle=half, low=low, chance=p, line=lines[half, low][p], share=share(d), half=half_of(d), overlap=[float(np.mean(v[j])) for j in range(len(rates))]))
        r = out["rows"][-1]
        print(half, low, p, round(r["line"], 2), np.round(r["share"], 2), round(r["half"]), "overlap", np.round(r["overlap"], 2))
    for (half, turn), d in turned.items():
        out["turned"].append(dict(half_angle=half, low=lowest[half], turn=turn, share=share(d), half=half_of(d)))
        print("wind wrong", half, turn, np.round(share(d), 2), half_of(d))
    save("wind_cone", out)
