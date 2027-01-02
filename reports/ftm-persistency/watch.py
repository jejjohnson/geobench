"""The detector of chapter 26: what each pass of Sentinel-2 reads at the well, and at places
where nothing leaks."""

import numpy as np
from gas import BANDS, leak, passes, pixels, tables
from numpy.lib.stride_tricks import sliding_window_view
from scipy.ndimage import maximum_filter
from scipy.signal import fftconvolve

from geobench.tutorials.settings import read_settings


CONFIG = read_settings(__file__)
TONNE = 1000.0  # kg
B11, B12 = BANDS.index("B11"), BANDS.index("B12")


def log_ratio(light):
    """ln(band 11 / band 12): methane raises it."""
    return np.log(light[..., B11, :, :] / light[..., B12, :, :])


def ground(light, days):
    """The log ratio of the bare ground for each satellite: the middle of its clean days."""
    logs = log_ratio(light)
    return {
        craft: np.median(
            [
                x
                for x, d in zip(logs, days, strict=True)
                if d["craft"] == craft and d["day"] in CONFIG["clean"]
            ],
            0,
        )
        for craft in {d["craft"] for d in days}
    }


def signal(light, before):
    """What has changed since the clean days, with the middle pixel at zero."""
    s = log_ratio(light) - before
    return s - np.median(s)


def shapes():
    """A leak of 1 t/h (ppm m) in each direction, less its mean, divided so that a sum of
    products with a picture of gas gives the leak in t/h."""
    c, out = CONFIG["plume"], []
    side = 2 * c["half"]
    for k in range(c["directions"]):
        gas = pixels(
            leak(
                (side, side),
                TONNE,
                c["wind"],
                360 * k / c["directions"],
                (c["half"], c["half"]),
            )
        )
        flat = gas - gas.mean()
        out.append(flat / (flat**2).sum())
    return np.array(out)


def slope(table, path):
    """The signal of 1 ppm m of faint gas."""
    faint = CONFIG["plume"]["faint"]
    return float(table["two"](faint, path)) / faint


def readings(s, forms, per_gas):
    """The leak that fits best at every pixel, t/h, and its direction (a number of
    `forms`). The best place within `reach` counts."""
    of = np.array([fftconvolve(s, f[::-1, ::-1], mode="same") for f in forms]) / per_gas
    wide = 2 * CONFIG["reach"] + 1
    near = maximum_filter(of, (1, wide, wide))
    return near.max(0), near.argmax(0)


def reading_at(s, forms, per_gas, place):
    """The same at one place, without the rest of the picture: the leak and its direction."""
    half, reach = CONFIG["plume"]["half"], CONFIG["reach"]
    row, column = place
    a, b = row - half - reach, column - half - reach
    n = 2 * (half + reach)
    windows = sliding_window_view(s[a : a + n, b : b + n], (2 * half, 2 * half))
    size = (2 * half) ** 2
    near = (windows.reshape(-1, size) @ forms.reshape(-1, size).T).max(0)
    return float(near.max()) / per_gas, int(near.argmax())


def places():
    """Rows and columns of a grid of places, all far from the well."""
    c = CONFIG["places"]
    grid = np.arange(c["edge"], 2 * CONFIG["source"][0] - c["edge"] + 1, c["step"])
    at = np.stack(np.meshgrid(grid, grid, indexing="ij"), -1).reshape(-1, 2)
    far = np.hypot(*(at - CONFIG["source"]).T) >= c["away"]
    return at[far]


def leaking(days):
    """Whether the well leaked on these days, by what was published."""
    return (CONFIG["first"] <= days) & (days <= CONFIG["last"])


def is_plume(reading, noise):
    """Whether a reading at the well is called a plume."""
    return reading > CONFIG["line"] * noise


def record():
    """Everything the pages need from the pictures, one entry a pass."""
    light, days = passes("desert")
    table, before, forms, at = tables(), ground(light, days), shapes(), places()
    row, column = CONFIG["source"]
    well, toward, empty, empty_toward, signals = [], [], [], [], []
    for of, d in zip(light, days, strict=True):
        s = signal(of, before[d["craft"]])
        best, way = readings(s, forms, slope(table[d["craft"]], d["path"]))
        well.append(best[row, column])
        toward.append(way[row, column])
        empty.append(best[tuple(at.T)])
        empty_toward.append(way[tuple(at.T)])
        signals.append(s)
    return dict(
        days=np.array([d["day"] for d in days]),
        clouds=np.array([d["clouds"] for d in days]),
        well=np.array(well),
        toward=np.array(toward),
        empty=np.array(empty),
        empty_toward=np.array(empty_toward),
        places=at,
        signals=np.array(signals, "float32"),
    )
