"""Both sides of Panama: the maps, the readings, four distances, and one kernel for all of them."""

from functools import cache
from pathlib import Path

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components, dijkstra

from geobench.tutorials.kernels import matern
from geobench.tutorials.settings import read_settings


CONFIG = read_settings(__file__)


HERE = Path(__file__).parent
EARTH = 6371.0  # km
STEPS = list(CONFIG["steps"])
FAR = CONFIG["far"]  # km: what stands for "no way by sea"
LENGTHS = np.geomspace(*CONFIG["lengths"])  # km
NOISES = CONFIG["noises"]  # in units of the size of the kernel


def great_circle(a, b):
    """Kilometres along the surface between every (longitude, latitude) of `a` and of `b`: the haversine formula."""
    a, b = np.deg2rad(a), np.deg2rad(b)
    lon, lat = a[:, None, 0] - b[None, :, 0], a[:, None, 1] - b[None, :, 1]
    h = (
        np.sin(lat / 2) ** 2
        + np.cos(a[:, None, 1]) * np.cos(b[None, :, 1]) * np.sin(lon / 2) ** 2
    )
    return 2 * EARTH * np.arcsin(np.sqrt(np.clip(h, 0, 1)))


def flat(a, b, middle):
    """Kilometres on a flat map: a degree of longitude is as long as at the latitude `middle`."""
    d = np.deg2rad(a[:, None] - b[None]) * EARTH
    return np.hypot(d[..., 0] * np.cos(np.deg2rad(middle)), d[..., 1])


def network(wet, latitude, longitude, round_the_globe=False):
    """Every sea cell with its neighbours up to three cells away, if the straight line between them stays on the sea."""
    number = np.full(wet.shape, -1)
    number[wet] = np.arange(wet.sum())
    rows, columns = wet.shape
    j, i = np.nonzero(wet)
    along, froms, tos = np.linspace(0, 1, 13)[1:-1], [], []
    for up, right in STEPS:
        fine = j + up < rows
        fine &= round_the_globe | ((i + right >= 0) & (i + right < columns))
        a, b = j[fine], i[fine]
        for (
            t
        ) in along:  # a line through the corner of two cells must find both of them wet
            for nudge in (-1e-6, 1e-6):
                p, q = (
                    np.rint(a + t * up + nudge).astype(int),
                    np.rint(b + t * right - nudge * np.sign(right)).astype(int)
                    % columns,
                )
                keep = wet[p, q]
                a, b = a[keep], b[keep]
        keep = wet[a + up, (b + right) % columns]
        a, b = a[keep], b[keep]
        froms.append(number[a, b])
        tos.append(number[a + up, (b + right) % columns])
    froms, tos = np.concatenate(froms), np.concatenate(tos)
    places = np.c_[longitude[i], latitude[j]]
    one = np.deg2rad(places[froms] - places[tos])
    h = (
        np.sin(one[:, 1] / 2) ** 2
        + np.cos(np.deg2rad(places[froms][:, 1]))
        * np.cos(np.deg2rad(places[tos][:, 1]))
        * np.sin(one[:, 0] / 2) ** 2
    )
    km = 2 * EARTH * np.arcsin(np.sqrt(h))
    return coo_matrix((km, (froms, tos)), shape=(len(places),) * 2).tocsr()


@cache
def maps():
    """Places (longitude, latitude), temperatures (years x places), which ocean each place is in (0 Pacific, 1 Caribbean), the network."""
    with np.load(HERE / "data/march.npz") as d:
        wet = np.isfinite(d["sea"]).all(0)
        graph = network(wet, d["latitude"], d["longitude"])
        pieces, label = connected_components(graph, directed=False)
        assert pieces == 2
        j, i = np.nonzero(wet)
        places = np.c_[d["longitude"][i], d["latitude"][j]]
        ocean = (label != label[np.argmin(places[:, 1])]).astype(int)
        return places, d["sea"][:, wet].astype(float), ocean, graph


def by_sea(readings):
    """Kilometres by sea from every place to the places number `readings`."""
    *_, graph = maps()
    return np.minimum(dijkstra(graph, directed=False, indices=readings).T, FAR)


def distances(readings):
    """Three distances from every place to the readings, in km."""
    places, _, ocean, _ = maps()
    round_ = great_circle(places, places[readings])
    return dict(
        round=round_,
        apart=np.where(ocean[:, None] == ocean[readings][None], round_, FAR),
        sea=by_sea(readings),
    )


def fit(d, readings, sea):
    """One length and one noise for all years, with the best leave-one-out error, and the guess for every map (years x places)."""
    y = sea[:, readings]
    best, middle = None, y.mean(1, keepdims=True)
    size = (y - middle).std(1, keepdims=True)
    z = (y - middle) / size
    for length in LENGTHS:
        K = matern(d[readings], length)
        for noise in NOISES:
            inverse = np.linalg.inv(K + noise**2 * np.eye(len(readings)))
            weights = z @ inverse
            left_out = np.mean((size * weights / np.diag(inverse)) ** 2)
            if best is None or left_out < best[0]:
                best = left_out, length, noise, weights
    _, length, noise, weights = best
    return middle + size * (weights @ matern(d, length).T), float(length), noise
