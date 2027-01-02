"""The numbers of tutorial 4.2 (and of the widths in 4.1) from a film of a real plume: the
gas per metre of its way, how fast it goes, and what puffs in the wind of that morning say."""

import numpy as np
from puffs import CONFIG as SHARED, HERE, quantiles, save, widths
from scipy.ndimage import gaussian_filter, gaussian_filter1d, label

from geobench.tutorials.settings import read_settings


CONFIG = read_settings(__file__)
BOX = read_settings(HERE / "fetch_film.py")["box"]
SIZE = BOX["size"]
NORTH = BOX["south"] + SIZE * (np.arange(BOX["cells"][0]) + 0.5)
EAST = BOX["west"] + SIZE * (np.arange(BOX["cells"][1]) + 0.5)
RATE = CONFIG["rate"] / 3600


def read():
    with np.load(HERE / "data/film.npz") as file:
        return dict(file)


def outline(gas, over):
    """Where the plume is in one picture, and the ground's mean reading beside it."""
    filled = np.nan_to_num(gas)
    found, _ = label(gaussian_filter(filled, CONFIG["blur"]) > over)
    size = np.bincount(found.ravel())
    size[0] = 0
    large = size[found] > CONFIG["blob"]
    box = CONFIG["plume"]
    right = np.where(NORTH < box["wide"], box["right"], box["narrow"])
    along = (NORTH > box["from"]) & (NORTH < box["to"])
    inside = along[:, None] & (EAST > box["left"]) & (EAST < right[:, None])
    beside = along[:, None] & (EAST > CONFIG["clean"]["left"])
    beside = beside & (EAST < CONFIG["clean"]["right"]) & ~large & np.isfinite(gas)
    return large & inside, filled[beside].mean()


def slices(gas, over):
    """Each step to the north: the gas in kg per metre, its middle and its width   [m]."""
    plume, ground = outline(gas, over)
    kept = np.where(plume, np.nan_to_num(gas) - ground, 0)
    total = np.maximum(kept.sum(1), 0)
    with np.errstate(all="ignore"):
        middle = kept @ EAST / total
        wide = np.sqrt(np.maximum(kept @ EAST**2 / total - middle**2, 0))
    return total * SIZE / SHARED["ppm_m"], middle, wide


def through_the_mask(letter, line):
    """How wide a plume with Briggs' curves looks after `slices`, if the camera saw it without
    noise, with as much gas left in each step as the picture has   [m]."""
    usual, edges = CONFIG["over"][1], np.arange(*CONFIG["bins"])
    wide = widths(letter, np.maximum(NORTH, SIZE))[0]
    bell = np.exp(-0.5 * (EAST / wide[:, None]) ** 2) / (np.sqrt(2 * np.pi) * wide[:, None])
    middle = (edges[1:] + edges[:-1]) / 2
    mass = line.copy()
    for _ in range(CONFIG["rounds"]):
        gas = np.interp(NORTH, middle, mass)[:, None] * bell * SHARED["ppm_m"]
        kept, _, seen = slices(np.where(NORTH[:, None] > 0, gas, 0), usual)
        mass = mass * line / np.maximum(in_bins(kept, NORTH, edges), line / 10)
    good = lambda a, b: (a <= NORTH) & (b > NORTH) & np.isfinite(seen)
    return dict(
        wide=[float(np.median(seen[good(a, b)])) for a, b in zip(edges, edges[1:], strict=False)],
        gas=mass,
    )


def wind_of(film, name):
    """A function that gives one instrument's wind at a time   [m/s]."""
    k = list(read_settings(HERE / "fetch_film.py")["lidar"])
    speed = {"10": film["high"], "2": film["low"]}
    speed = speed[name] if name in speed else film["lidar"][k.index(int(name))]
    good = np.isfinite(speed)
    return lambda t: np.interp(t, film["when"][good], speed[good])


def tape(film, name, now):
    """Puffs that all go with one wind: for each age   [s] how far they are   [m], and the
    gas that they leave in a metre   [kg/m], Q / u(t_k)."""
    age = np.arange(0, now - film["when"][0] + 1, CONFIG["second"])
    speed = wind_of(film, name)(now - age)
    far = np.r_[0, np.cumsum((speed[1:] + speed[:-1]) / 2 * CONFIG["second"])]
    return age, far, RATE / speed, speed


def in_bins(values, at, edges):
    return np.array(
        [values[(at >= a) & (at < b)].mean() for a, b in zip(edges, edges[1:], strict=False)]
    )


def read_back(line, at, age, far, speed):
    """The leak that the gas per metre stands for, Q = line · u, and how long ago, twice: by
    the wind of the last minute for all gas, and by the wind of the tape   [kg/h, s]."""
    steady = speed[age <= CONFIG["last"]].mean()
    left = np.interp(at, far, age)
    known = at <= far[-1]
    return dict(
        wind=steady,
        flat=dict(leak=3600 * line * steady, ago=at / steady),
        tape=dict(
            leak=np.where(known, 3600 * line * np.interp(left, age, speed), None),
            ago=np.where(known, left, None),
        ),
    )


def found_again(first, second, low, high):
    """How far a piece of one picture has gone in the next: the shift that makes the two most
    alike   [m, east and north], and how alike they are then."""
    rule = CONFIG["match"]
    calm = lambda g: np.maximum(gaussian_filter(np.nan_to_num(g), rule["blur"]), 0)
    a, b = calm(first), calm(second)
    r0, r1 = np.searchsorted(NORTH, [low, high])
    c0, c1 = np.searchsorted(EAST, [rule["west"], rule["east"]])
    piece = a[r0:r1, c0:c1] - a[r0:r1, c0:c1].mean()
    best = (-1.0, 0, 0)
    for up in range(-rule["behind"], rule["ahead"] + 1):
        for aside in range(-rule["aside"], rule["aside"] + 1):
            other = b[r0 + up : r1 + up, c0 + aside : c1 + aside]
            other = other - other.mean()
            alike = (piece * other).sum() / np.sqrt((piece**2).sum() * (other**2).sum())
            best = max(best, (float(alike), aside, up))
    return dict(alike=best[0], east=best[1] * SIZE, north=best[2] * SIZE)


if __name__ == "__main__":
    film = read()
    i, j = np.searchsorted(NORTH, 0), np.searchsorted(EAST, 0)
    now = film["seen"][:, i, j].astype(float)
    edges = np.arange(*CONFIG["bins"])
    middles = (edges[1:] + edges[:-1]) / 2
    usual = CONFIG["over"][1]
    out = dict(now=now, edges=edges, bins=middles, frames=[], winds={})
    for gas in film["gas"]:
        each = [slices(gas, over) for over in CONFIG["over"]]
        line, middle, wide = slices(gas, usual)
        out["frames"].append(
            dict(
                line=gaussian_filter1d(line, CONFIG["smooth"] / SIZE),
                line_bins=in_bins(line, NORTH, edges),
                line_range=[in_bins(e[0], NORTH, edges) for e in each],
                middle=np.where(np.isfinite(middle), middle, None),
                wide=[
                    quantiles(wide[(NORTH >= a) & (NORTH < b) & np.isfinite(wide)])
                    for a, b in zip(edges, edges[1:], strict=False)
                ],
                mass=[e[0].sum() * SIZE for e in each],
                masked={
                    m: through_the_mask(m, in_bins(line, NORTH, edges)) for m in CONFIG["masked"]
                },
            )
        )
    for name in CONFIG["winds"]:
        rows = []
        for k, t in enumerate(now):
            age, far, line, speed = tape(film, name, t)
            # the same gas in the same steps, as far as the record goes
            whole = edges[1:] <= far[-1]
            says = np.diff(np.interp(edges, far, age)) * RATE / np.diff(edges)
            seen = out["frames"][k]["line_bins"]
            rows.append(
                dict(
                    far=far[:: CONFIG["kept"]],
                    age=age[:: CONFIG["kept"]],
                    line=line[:: CONFIG["kept"]],
                    says=np.where(whole, says, None),
                    reach=far[-1],
                    alone=(age * speed).max(),
                    read=read_back(seen, middles, age, far, speed),
                )
            )
        say = np.concatenate([[v for v in r["says"] if v is not None] for r in rows]).astype(float)
        see = np.concatenate(
            [
                out["frames"][k]["line_bins"][: sum(v is not None for v in r["says"])]
                for k, r in enumerate(rows)
            ]
        )
        # one factor for the whole film, since the picture's scale and the height of the gas
        # aren't known: the median of the logs
        fit = lambda s: float(np.exp(np.median(np.log(see / s))))
        miss = lambda s: float(np.exp(np.sqrt(np.mean(np.log(see / (fit(s) * s)) ** 2))))
        flat = np.full_like(say, say.mean())
        out["winds"][name] = dict(
            rows=rows,
            factor=fit(say),
            miss=miss(say),
            flat=miss(flat),
            alike=float(np.corrcoef(np.log(say), np.log(see))[0, 1]),
            n=len(say),
        )
        print(
            name,
            {k: np.round(v, 2) for k, v in out["winds"][name].items() if k != "rows"},
            [round(r["reach"]) for r in rows],
            "alone",
            [round(r["alone"]) for r in rows],
        )
    # the same on the steps that every record reaches, and picture by picture
    both = [
        np.all([[v is not None for v in w["rows"][k]["says"]] for w in out["winds"].values()], 0)
        for k in range(len(now))
    ]
    def scatter(ratio):  # as `miss`, around the best scale for these steps alone
        log = np.log(ratio)
        return float(np.exp(np.sqrt(np.mean((log - np.median(log)) ** 2))))

    for name, w in out["winds"].items():
        per = [
            (f["line_bins"], np.array(q["says"], float), ok)
            for f, q, ok in zip(out["frames"], w["rows"], both, strict=True)
        ]
        ratio = np.concatenate([(a / b)[ok] for a, b, ok in per])
        plain = np.concatenate([a[ok] for a, _, ok in per])
        w["common"] = dict(puffs=scatter(ratio), flat=scatter(plain), n=len(ratio))
        w["each"] = [
            [scatter((a / b)[np.isfinite(b)]), scatter(a[np.isfinite(b)])] for a, b, _ in per
        ]
        print(name, "common", w["common"], "each", np.round(w["each"], 2).tolist())
    moves = []
    for a, b in ((0, 1), (1, 2), (0, 2)):
        for low, high in CONFIG["match"]["bands"]:
            m = found_again(film["gas"][a], film["gas"][b], low, high)
            dt = now[b] - now[a]
            i = np.searchsorted(NORTH, (low + high) / 2)
            lean = film["lean"][:, :, i, j]
            m |= dict(
                pair=[a, b],
                band=[low, high],
                seconds=dt,
                speed=np.hypot(m["north"], m["east"]) / dt,
                lean=(lean[b] - lean[a]),
                wind={
                    n: wind_of(film, n)(np.arange(now[a], now[b])).mean() for n in CONFIG["winds"]
                },
            )
            moves.append(m)
            print(
                m["pair"],
                m["band"],
                f"alike {m['alike']:.2f} N {m['north']:.0f} E {m['east']:.0f} {m['speed']:.1f} m/s",
                {n: round(float(v), 1) for n, v in m["wind"].items()},
                np.round(m["lean"], 2),
            )
    out["moves"] = moves
    for f in out["frames"]:
        print(
            np.round(f["line_bins"] * 1000, 1),
            np.round([w[1] for w in f["wide"]]),
            np.round(f["mass"], 1),
        )
    for f in out["frames"]:
        print({m: np.round(v["wide"]).tolist() for m, v in f["masked"].items()})
    print("Briggs", {m: np.round(widths(m, middles)[0]).tolist() for m in "BCDE"})
    for name in ("10", "11"):
        for r in out["winds"][name]["rows"]:
            q = r["read"]
            tidy = lambda v: [None if z is None else round(float(z)) for z in v]
            print(
                name,
                round(q["wind"], 1),
                "flat",
                tidy(q["flat"]["leak"]),
                tidy(q["flat"]["ago"]),
                "tape",
                tidy(q["tape"]["leak"]),
                tidy(q["tape"]["ago"]),
            )
    save("film", out)
