"""Tutorial 12.4: how often the filter cries gas where there is none, and how large a
leak must be before it is found, with plumes put into the real desert."""

import numpy as np
from ground import Desert, learn, save, score, without_levels
from scipy.ndimage import binary_dilation, label
from scipy.optimize import curve_fit
from scipy.stats import median_abs_deviation, norm

from geobench.tutorials.settings import read_settings
from geobench.worlds.referees.gaussian_plume import gaussian_plume_column


CONFIG = read_settings(__file__)
TOUCH = np.ones((3, 3))  # pixels that share a corner touch


def finds(scores, line, least):
    """The groups of at least so many touching pixels above a line, numbered."""
    names, count = label(scores > line, TOUCH)
    sizes = np.bincount(names.ravel(), minlength=count + 1)
    keep = sizes >= least
    keep[0] = False
    return np.where(keep[names], names, 0), int(keep.sum())


def seen(rate, start, width):
    """The chance to find a leak: an S-curve in the logarithm of its rate."""
    return norm.cdf((np.log(rate) - np.log(start)) / width)


if __name__ == "__main__":
    d = Desert()
    rng = np.random.default_rng(CONFIG["seed"])
    ln = np.log(d.light)
    mean, operator = learn(ln[d.clean])
    covariance = np.asarray(operator.as_matrix())
    raw, expected = score(ln, mean, operator, d.faint)
    weights = np.linalg.solve(covariance, d.faint) * expected**2

    # every column of the detector has a level of its own
    flat = without_levels(raw, d.clean)
    maps = {"one mean": raw, "a mean for each column": flat}
    spread = {}
    for name, m in maps.items():
        clean = m[d.clean]
        noise = float(clean.std())
        spread[name] = dict(
            noise=noise,
            middle=float(median_abs_deviation(clean, scale="normal")),
            above={
                str(z): [float((clean > z * noise).mean()), float(norm.sf(z))]
                for z in CONFIG["lines"]
            },
            below={str(z): float((clean < -z * noise).mean()) for z in CONFIG["lines"]},
            bins=np.histogram(clean / noise, np.arange(-8, 8.01, 0.25))[0].tolist(),
            beyond=int((clean > 8 * noise).sum()),  # above the last bin
        )
    noise = spread["a mean for each column"]["noise"]
    relative = d.noise / d.light[d.clean].mean(0)
    instrument = float(np.sqrt(np.sum((weights * relative) ** 2)))

    # false finds in the clean desert, for each rule
    calm = np.where(d.clean, flat, -np.inf)
    square = d.clean.sum() * d.pixel[0] * d.pixel[1] / 1e6  # km2
    false = [
        dict(
            line=z,
            least=n,
            count=finds(calm, z * noise, n)[1],
            # the same rule on the negative side, where no gas can be
            mirror=finds(np.where(d.clean, -flat, -np.inf), z * noise, n)[1],
        )
        for z, n in CONFIG["rules"]
    ]

    # leaks of known size in clean places, along the wind of the rows
    along, across = CONFIG["reach"]
    size = float(np.sqrt(d.pixel[0] * d.pixel[1]))
    x = (np.arange(along) + 0.5) * size
    y = (np.arange(across) - across // 2) * size
    unit = d.print.unit  # kg m-2 in 1 ppm m
    amounts = np.geomspace(*CONFIG["gas"][:2], CONFIG["gas"][2])
    read = np.log(d.print.kept(amounts)) @ weights  # what the filter reads of them
    places = []
    while len(places) < CONFIG["into"]:
        r = rng.integers(0, d.clean.shape[0] - across)
        c = rng.integers(0, d.clean.shape[1] - along)
        if d.clean[r : r + across, c : c + along].all():
            places.append((r, c))
    rates = np.geomspace(*CONFIG["leaks"][:2], CONFIG["leaks"][2])
    chance = {}
    for wind in CONFIG["winds"]:
        one = gaussian_plume_column(1 / 3600, wind, x, y, size).T / unit  # ppm m
        for z, n in CONFIG["rules"]:
            if wind != CONFIG["wind"] and (z, n) != CONFIG["rule"]:
                continue
            share = []
            for q in rates:
                gas = np.interp(q * one, np.r_[0, amounts], np.r_[0, read])
                own = q * one > CONFIG["own"] * (q * one).max()
                hits = 0
                for r, c in places:
                    piece = flat[r : r + across, c : c + along]
                    before = finds(piece, z * noise, n)[0] > 0
                    after = finds(piece + gas, z * noise, n)[0]
                    # a find that the plume made, not one that was there already
                    new = np.unique(after[(after > 0) & own & ~before])
                    hits += bool(len(new))
                share.append(hits / len(places))
            fit = CONFIG["curve"]
            (half, width), _ = curve_fit(
                seen, rates, share, p0=fit["start"], bounds=(fit["low"], fit["high"])
            )
            chance[f"{wind} {z} {n}"] = dict(
                wind=wind,
                line=z,
                least=n,
                share=share,
                half=float(half),
                nine=float(half * np.exp(width * norm.ppf(0.9))),
                width=float(width),
            )

    # what each find is like: its brightness, and what the target cannot explain
    centre = np.asarray(mean).ravel()
    inverse = np.linalg.inv(covariance)
    left = ln - centre - raw[..., None] * d.faint
    left = np.einsum("...i,ij,...j->...", left, inverse, left) / (len(centre) - 1)
    bright = ln.mean(-1)

    def look(mine):
        near, far = (binary_dilation(mine, TOUCH, k) for k in CONFIG["ring"])
        ring = far & ~near & d.clean
        return dict(
            pixels=int(mine.sum()),
            mean=float(flat[mine].mean()),
            bright=float(np.exp(bright[mine].mean() - bright[ring].mean())),
            left=float(np.median(left[mine])),
        )

    line, least = CONFIG["rule"]
    names = finds(calm, line * noise, least)[0]
    wrong = []
    for name in np.unique(names[names > 0]):
        rows, columns = np.nonzero(names == name)
        wrong.append(
            dict(row=int(rows.mean()), column=int(columns.mean())) | look(names == name)
        )

    # what the filter says at the published sources
    published, sources = [], set()
    groups, everything = finds(flat, line * noise, least)
    for p in d.published:
        k = CONFIG["hit"]
        rows, columns = (
            slice(max(p[a] - k, 0), p[a] + k + 1) for a in ("row", "column")
        )
        here = np.unique(groups[rows, columns])
        here = here[here > 0]
        sources |= set(here.tolist())
        published.append(
            p
            | (look(np.isin(groups, here)) if len(here) else {})
            | dict(
                found=bool(len(here)),
                top=float(flat[rows, columns].max() / noise),
            )
        )
    rows, columns = CONFIG["show"]["rows"], CONFIG["show"]["columns"]
    quiet = flat[slice(*rows), slice(*columns)]
    if not d.clean[slice(*rows), slice(*columns)].all():
        raise ValueError("the piece that is shown has a plume in it")
    save(
        "smallest_plume",
        dict(
            expected=expected,
            spread=spread,
            instrument=instrument,
            pixel=size,
            unit=unit,
            square=float(square),
            clean=int(d.clean.sum()),
            false=false,
            wrong=wrong,
            left=float(np.median(left[d.clean])),
            rule=CONFIG["rule"],
            rates=rates.tolist(),
            chance=chance,
            published=published,
            everything=everything,
            sources=len(sources),  # finds at a published source
            strange=float((left[d.clean] > CONFIG["strange"]).mean()),
            own=CONFIG["own"],
            quiet=quiet.tolist(),
            # ppm m that 1 kg/h makes in a wind of 1 m/s: rows across, columns along
            plume=(gaussian_plume_column(1 / 3600, 1.0, x, y, size).T / unit).tolist(),
            amounts=amounts[::8].tolist(),
            read=read[::8].tolist(),
        ),
    )
