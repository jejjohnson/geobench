"""The satellite's side of chapter 29: a year of TROPOMI in cells, the ground each cell's
air came over, and the fit of a map of emission to both."""

from pathlib import Path

import numpy as np

from geobench.tutorials.inversions import closed_answer
from geobench.tutorials.settings import read_settings


HERE = Path(__file__).resolve().parent
CONFIG = read_settings(__file__)
SOUTH, NORTH, WEST, EAST = CONFIG["grid"]["box"]
STEP = CONFIG["grid"]["step"]
LATS = np.arange(SOUTH + STEP / 2, NORTH, STEP)
LONS = np.arange(WEST + STEP / 2, EAST, STEP)
SHAPE = (len(LATS), len(LONS))
DEGREE = 111.2  # km in a degree of latitude
AREA = (DEGREE * 1e3 * STEP) ** 2 * np.cos(np.radians(LATS))[:, None] * np.ones(SHAPE)
START = np.datetime64("2024-01-01T00", "h").astype("i8")
COLUMNS = [
    "look",
    "hour",
    "cell",
    "methane",
    "count",
    "height",
    "pressure",
    "kernel",
    "lat",
    "lon",
    "albedo",
    "time_of_day",
]


def inside(box, lat, lon):
    """Whether a place is in a box of south, north, west and east."""
    south, north, west, east = box
    return (lat >= south) & (lat < north) & (lon >= west) & (lon < east)


def region(name):
    """Which cells of the map are in a region: 1, 0 or the share of the cell inside."""
    south, north, west, east = CONFIG["regions"][name]
    tall = np.clip(
        np.minimum(LATS + STEP / 2, north) - np.maximum(LATS - STEP / 2, south), 0, None
    )
    broad = np.clip(
        np.minimum(LONS + STEP / 2, east) - np.maximum(LONS - STEP / 2, west), 0, None
    )
    return np.outer(tall, broad) / STEP**2


def cell_of(lat, lon):
    """The number of the cell a place is in, -1 outside the map."""
    row = np.floor((np.asarray(lat) - SOUTH) / STEP).astype(int)
    column = np.floor((np.asarray(lon) - WEST) / STEP).astype(int)
    there = (row >= 0) & (row < SHAPE[0]) & (column >= 0) & (column < SHAPE[1])
    return np.where(there, row * SHAPE[1] + column, -1)


def _unstriped(values, rest, column):
    """One look without its stripes: each detector column's middle, over its neighbours'."""
    c = CONFIG["cells"]
    here = np.unique(column)
    middle = {
        k: np.median(rest[abs(column - k) < 1])
        if (column == k).sum() > c["rows"]
        else 0
        for k in here
    }
    smooth = {
        k: np.median([middle[q] for q in here if abs(q - k) <= c["near"]]) for k in here
    }
    return values - np.array([middle[k] - smooth[k] for k in column])


def read_cells():
    """Every look as the mean of its good readings in each cell: a dict of columns."""
    c = CONFIG["cells"]
    with np.load(HERE / "data/tropomi.npz") as held:
        d = {k: held[k] for k in held.files}
    good = (d["quality"] == 100) & inside(CONFIG["grid"]["box"], d["lat"], d["lon"])
    d = {k: v[good] for k, v in d.items()}
    rows = []
    for look in np.unique(d["orbit"]):
        m = d["orbit"] == look
        if m.sum() < c["readings"]:
            continue
        g = {k: v[m] for k, v in d.items()}
        x = g["x"].astype(float)
        plain = np.c_[np.ones(len(x)), g["lat"], g["lon"], g["height"] / 1e3]
        rest = x - plain @ np.linalg.lstsq(plain, x, rcond=None)[0]
        x = _unstriped(x, rest, g["column"])
        cell = cell_of(g["lat"], g["lon"])
        count = np.bincount(cell, minlength=AREA.size)
        kept = np.flatnonzero(count >= c["least"])

        def mean(values, cell=cell, count=count, kept=kept):
            return np.bincount(cell, values, AREA.size)[kept] / count[kept]

        hour = np.median(g["time"].astype("i8")) / 3.6e6 - START
        held = [mean(v) for v in (x, g["height"], g["pressure"], g["kernel"][:, 0])]
        where = [mean(g[k]) for k in ("lat", "lon", "albedo")]
        one = np.ones(len(kept))
        rows.append(
            np.c_[
                look * one, hour * one, kept, held[0], count[kept], *held[1:], *where,
                hour % 24 * one,
            ]
        )  # fmt: skip
    table = dict(zip(COLUMNS, np.concatenate(rows).T, strict=True))
    b = CONFIG["looks"]
    keep = inside(b["box"], table["lat"], table["lon"]) & (
        table["height"] < b["highest"]
    )
    core = keep & inside(b["core"], table["lat"], table["lon"])
    _, which = np.unique(table["look"], return_inverse=True)
    keep &= np.bincount(which, core)[which] >= b["least"]
    return {k: v[keep] for k, v in table.items()}


def read_wind(stretch=1.0):
    """The mean wind of the mixed layer, east + i north (m/s), by hour, latitude from the
    south and longitude; and the two axes."""
    w = CONFIG["wind"]
    with np.load(HERE / "data/winds.npz") as held:
        wind = held["u100"] + 1j * held["v100"]
        deep = held["depth"] > w["deep"]
        lat, lon = held["lat"], held["lon"]
    turn = w["factor"] * np.exp(1j * np.radians(w["turn"]))
    wind = wind * np.where(deep, turn, 1.0) * stretch
    return wind[:, ::-1].astype("c8"), lat[::-1], lon


def _at(field, lat, lon, a, b, hour):
    """A field of (hour, lat, lon) between its points."""
    y = np.clip((a - lat[0]) * 4, 0, len(lat) - 1.001)
    x = np.clip((b - lon[0]) * 4, 0, len(lon) - 1.001)
    t = np.clip(hour, 0, len(field) - 1.001)
    i, j, k = y.astype(int), x.astype(int), t.astype(int)
    y, x, t = y - i, x - j, t - k
    out = 0
    for dk, wk in ((0, 1 - t), (1, t)):
        for di, wi in ((0, 1 - y), (1, y)):
            for dj, wj in ((0, 1 - x), (1, x)):
                out = out + field[k + dk, i + di, j + dj] * wk * wi * wj
    return out


def wrong_wind(wind, lat, lon, size, rng):
    """The same wind with an error of `size` m/s in each part, alike over some hours and
    some hundred kilometres."""
    e = CONFIG["error"]
    knots = [
        np.arange(0, n * s + m, m)
        for n, s, m in (
            (wind.shape[0], 1.0, e["hours"]),
            (len(lat), 0.25, e["degrees"]),
            (len(lon), 0.25, e["degrees"]),
        )
    ]
    shape = [len(k) + 1 for k in knots]
    loose = rng.standard_normal(shape) + 1j * rng.standard_normal(shape)
    for axis, (n, s, m) in enumerate(
        zip(wind.shape, (1.0, 0.25, 0.25), (e["hours"], e["degrees"], e["degrees"]))
    ):
        at = np.arange(n) * s / m
        low, part = at.astype(int), at % 1
        part = part.reshape([-1 if k == axis else 1 for k in range(3)])
        # cosine and sine keep the spread the same between two knots
        loose = np.take(loose, low, axis) * np.cos(part * np.pi / 2) + np.take(
            loose, low + 1, axis
        ) * np.sin(part * np.pi / 2)
    return (wind + size * loose).astype("c8")


def footprints(table, wind, lat, lon, rng, ends):
    """Hours that the air over each reading spent over each cell before it was seen, in the
    last `end` hours, for each of `ends`: (end, reading, cell)."""
    f = CONFIG["footprint"]
    n, parts, dt = len(table["hour"]), f["particles"], f["step"]
    a = (table["lat"][:, None] + rng.uniform(-STEP / 2, STEP / 2, (n, parts))).ravel()
    b = (table["lon"][:, None] + rng.uniform(-STEP / 2, STEP / 2, (n, parts))).ravel()
    hour, own = np.repeat(table["hour"], parts), np.repeat(np.arange(n), parts)

    def gusts():
        return f["gust"] * (
            rng.standard_normal(len(a)) + 1j * rng.standard_normal(len(a))
        )

    gust, keep = gusts(), np.exp(-dt / f["memory"])
    time = np.zeros((n, AREA.size), "f4")
    out = []
    for step in range(round(max(ends) / dt)):
        cell = cell_of(a, b)
        on = cell >= 0
        spent = np.bincount(own[on] * AREA.size + cell[on], minlength=time.size)
        time += spent.reshape(time.shape).astype("f4") * (dt / parts)
        move = (_at(wind, lat, lon, a, b, hour - dt / 2) + gust) * dt * 3.6 / DEGREE
        a = a - move.imag
        b = b - move.real / np.cos(np.radians(a))
        hour = hour - dt
        gust = keep * gust + np.sqrt(1 - keep**2) * gusts()
        if round((step + 1) * dt, 6) in ends:
            out.append(time.copy())
    return out


def slopes(table, time):
    """What one t/h from each cell adds to each reading, ppb."""
    dry = table["pressure"] / 100 / 1013.25 * CONFIG["ppb"]  # kg/m2 in one ppb
    return time * (1e3 / AREA.ravel()) * (table["kernel"] / dry)[:, None].astype("f4")


class Fit:
    """Readings and slopes without each look's background, ready for any fit."""

    def __init__(self, table, slope, background="tilted", readings=None):
        c = CONFIG["noise"]
        self.look = np.unique(table["look"], return_inverse=True)[1]
        self.month = np.array(
            [table["hour"][self.look == k][0] / 24 for k in range(self.look.max() + 1)]
        )
        self.weight = 1 / np.sqrt(c["cell"] ** 2 + c["reading"] ** 2 / table["count"])
        p, q = table["lat"] - LATS.mean(), table["lon"] - LONS.mean()
        one, high = np.ones(len(p)), table["height"] / 1e3
        shapes = dict(
            flat=[one],
            plane=[one, p, q],
            tilted=[one, p, q, high],
            bent=[one, p, q, high, p * p, p * q, q * q],
        )[background]
        self.bases = []
        for k in range(self.look.max() + 1):
            m = np.flatnonzero(self.look == k)
            on = np.stack([s[m] for s in shapes], 1) * self.weight[m][:, None]
            self.bases.append((m, np.linalg.qr(on)[0]))
        self.slope = self.strip(slope)
        self.y = self.strip(table["methane"] if readings is None else readings)

    def strip(self, values):
        """Weighted values without the background of each look."""
        out = np.empty(values.shape, "f8")
        for m, q in self.bases:
            w = self.weight[m] if values.ndim == 1 else self.weight[m][:, None]
            held = values[m] * w
            out[m] = held - q @ (q.T @ held)
        return out

    def by_look(self, maps, y=None):
        """Normal equations of a few maps (t/h by cell, in columns), one pair a look."""
        on, y = self.slope @ maps, self.y if y is None else y
        return (
            np.stack([on[m].T @ on[m] for m, _ in self.bases]),
            np.stack([on[m].T @ y[m] for m, _ in self.bases]),
        )

    def field(self, prior, loose, y=None, looks=None):
        """A map of emission pulled to `prior` with spreads `loose` (t/h by cell), and the
        share of each cell that comes from the readings."""
        y = self.y if y is None else y
        m = slice(None) if looks is None else np.isin(self.look, looks)
        s, y, infl = self.slope[m], y[m], CONFIG["noise"]["alike"]
        # the readings of neighbouring cells miss alike, so they count for fewer
        noise = np.full(len(y), float(infl))
        more, solid = closed_answer(s, y - s @ prior, noise, np.diag(loose**2))
        return prior + more, np.eye(len(solid)) - solid / loose**2
