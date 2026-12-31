"""10.1: the signal of a plume in ten bands of eight satellites, and three ways to get it wrong."""

import json

import numpy as np
from bands import HERE, gaussian, instruments, light, plume_depth, window
from radtrax.instrument import SpectralResponseFunction

from geobench.tutorials.settings import read_settings


CONFIG = read_settings(__file__)
BANDS = read_settings(HERE / "bands.py")


def signal(row, clean, more):
    """The share of the band's light that the plume takes."""
    return 1 - (row @ more) / (row @ clean)


if __name__ == "__main__":
    plume, amounts, out = CONFIG["plume"], np.geomspace(*CONFIG["plumes"]), {}
    names = ("long", "short")
    clean, depth, nm = {w: light(w) for w in names}, {w: plume_depth(w) for w in names}, {w: window(w) for w in names}

    # every satellite, the right order and the wrong one
    table = {}
    for name, (w, row) in instruments().items():
        right = np.array([signal(row, clean[w], clean[w] * np.exp(-x * depth[w])) for x in amounts])
        mean = row @ depth[w]  # the average of the absorption, taken first
        wrong = 1 - np.exp(-amounts * mean)
        lit = (row * clean[w]) @ depth[w] / (row @ clean[w])  # the same, weighed with the light that is left
        middle = float(row @ nm[w])
        # the full width at half of the height of a channel, and the area over the height of a wide band
        wide = BANDS["narrow"][name]["fwhm"] if name in BANDS["narrow"] else float(1 / (row.max() / np.gradient(nm[w])[row.argmax()]))
        one = float(signal(row, clean[w], clean[w] * np.exp(-plume * depth[w])))
        table[name] = dict(
            window=w, middle=middle, wide=wide, clear=float(row @ clean[w]), signal=one, wrong=float(1 - np.exp(-plume * mean)), small=float(1 - np.exp(-plume * lit)),
            curve=right.tolist(), wrongs=wrong.tolist(),
        )
        # channels round this one that sit a bit beside where one thinks: the false plume, in columns of the background
        table[name]["shift"] = []
        if wide < 50:
            beside = middle + wide * np.linspace(-1, 1, CONFIG["beside"])
            sharp = gaussian(w, beside, wide)
            for s in CONFIG["shifts"]:
                moved = gaussian(w, beside + s * wide, wide)
                false = 1 - (moved @ clean[w]) / (sharp @ clean[w])
                real = 1 - (sharp @ (clean[w] * np.exp(-plume * depth[w]))) / (sharp @ clean[w])
                table[name]["shift"].append(float(np.sqrt(np.mean(false**2) / np.mean(real**2)) * plume))
        # a coarser spectrum
        table[name]["coarse"] = []
        for step in CONFIG["steps"]:
            k = round(step / CONFIG["steps"][0])
            errors = []
            for start in np.unique(np.linspace(0, k - 1, CONFIG["starts"]).astype(int)):
                r = row[start::k]
                if r.sum() > 0:
                    errors.append(signal(r, clean[w][start::k], (clean[w] * np.exp(-plume * depth[w]))[start::k]) / one - 1)
            table[name]["coarse"].append(float(np.sqrt(np.mean(np.square(errors)))) if errors else None)
        t = table[name]
        print(f"{name:15s} {middle:7.1f} nm, {wide:6.2f} wide, clear {t['clear']:.2f}, plume takes {100 * one:6.2f} %, wrong order {100 * t['wrong']:6.2f} ({t['wrong'] / one:.2f}), lit {t['small'] / one:.2f}, shift {np.round(t['shift'], 3)}, coarse {np.round(t['coarse'], 3)}")
    out["satellites"], out["amounts"] = table, amounts.tolist()

    # a box in place of the measured band, from the two numbers that people quote
    box = CONFIG["box"]
    middles = np.array([box["middle"], table[box["of"]]["middle"]])  # as quoted, and as measured
    rows = np.asarray(SpectralResponseFunction(wavelengths_hr_nm=nm["long"], band_centers_nm=middles, band_widths_nm=np.full(2, box["width"]), band_names=("quoted", "measured"), srf_type="rectangular").matrix)
    out["box"] = [float(signal(r, clean["long"], clean["long"] * np.exp(-plume * depth["long"])) / table[box["of"]]["signal"]) for r in rows]
    print(f"a box in place of {box['of']} sees {np.round(out['box'], 3)} of the signal, at {middles} nm")

    # how much each gas takes of each window
    out["gases"] = {w: {g: float(light(w, gases=(g,)).mean()) for g in ("CH4", "H2O", "CO2")} for w in names}

    # one window, cut into channels of one width: what they know together, over what the finest ones know
    out["widths"] = {}
    widths = np.geomspace(*CONFIG["widths"])
    for w, (low, high) in CONFIG["windows"].items():
        inside = (nm[w] >= low) & (nm[w] <= high)
        x, a, b = nm[w][inside], clean[w][inside], (clean[w] * np.exp(-plume * depth[w]))[inside]
        d = np.gradient(x)
        known, blind = [], []
        for width in widths:
            n = max(1, round((high - low) / width))
            part = np.minimum(((x - low) / (high - low) * n).astype(int), n - 1)
            lit, less = np.bincount(part, a * d, n), np.bincount(part, (a - b) * d, n)
            keep = lit > 0
            lit, s = lit[keep], less[keep] / lit[keep]
            known.append(float(np.sqrt((lit * s**2).sum())))  # the ground's brightness is known
            blind.append(float(np.sqrt((lit * (s - (lit * s).sum() / lit.sum()) ** 2).sum())))  # it is read from the same channels
        out["widths"][w] = dict(width=[(high - low) / max(1, round((high - low) / v)) for v in widths], known=(np.array(known) / known[0]).tolist(), blind=(np.array(blind) / known[0]).tolist())
        print(w, "known", np.round(out["widths"][w]["known"], 2), "blind", np.round(out["widths"][w]["blind"], 2))

    # the light in small bins, for the live figures: a mean over bins of a mean is still the right order
    save = {}
    for w, (low, high, step) in CONFIG["binned"].items():
        n = round((high - low) / step)
        inside = (nm[w] >= low) & (nm[w] < high)
        part = np.minimum(((nm[w][inside] - low) / step).astype(int), n - 1)
        d = np.gradient(nm[w])[inside]
        mean = lambda v, part=part, d=d, n=n: np.bincount(part, v * d, n) / np.bincount(part, d, n)
        save[w] = np.array([mean((clean[w] * np.exp(-x * depth[w]))[inside]) for x in CONFIG["levels"]])
        save[f"{w}_depth"] = mean(depth[w][inside])
        for g in ("CH4", "H2O", "CO2"):
            save[f"{w}_{g}"] = mean(light(w, gases=(g,))[inside])
    np.savez_compressed(HERE / "fits/bands.npz", **save)
    (HERE / "fits/bands.json").write_text(json.dumps(out))
