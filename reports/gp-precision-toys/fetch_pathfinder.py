"""Satellite sea surface temperature in geobench's Gulf Stream box, one month of passes.

    python fetch_pathfinder.py 201804 data/pathfinder_201804.npz     # about 2 minutes

AVHRR Pathfinder 5.3 (NOAA NCEI, https://doi.org/10.7289/v52j68xx), 4 km, day and night, no
account needed. Each global file is 40 MB; this reads only the 1 to 2 MB that hold the box
33 to 43 N, 55 to 65 W, by byte ranges. Needs h5py, numpy and curl. The output holds
lat, lon, and for each pass <date><d|n>_t (deg C) and _q (quality 0 to 5; 4 and 5 are good).
"""

import h5py, re, subprocess, numpy as np, io, time, sys
from concurrent.futures import ProcessPoolExecutor

B = "https://www.ncei.noaa.gov/data/oceans/pathfinder/Version5.3/L3C/2018/data/"


class R(io.RawIOBase):
    def __init__(s, u):
        s.u = u
        s.p = 0
        s.c = {}
        h = subprocess.run(
            ["curl", "-sSI", "-m", "30", "--retry", "3", u],
            capture_output=True,
            text=True,
        ).stdout
        s.n = int(re.findall(r"(?i)content-length: (\d+)", h)[-1])

    def seekable(s):
        return True

    def readable(s):
        return True

    def tell(s):
        return s.p

    def seek(s, o, w=0):
        s.p = o if w == 0 else s.p + o if w == 1 else s.n + o
        return s.p

    def readinto(s, b):
        n = min(len(b), s.n - s.p)
        K = 1 << 18
        out = b""
        q = s.p
        while len(out) < n:
            k = q // K
            if k not in s.c:
                s.c[k] = subprocess.run(
                    [
                        "curl",
                        "-sS",
                        "-m",
                        "60",
                        "--retry",
                        "3",
                        "-r",
                        f"{k * K}-{min((k + 1) * K, s.n) - 1}",
                        s.u,
                    ],
                    capture_output=True,
                    check=True,
                ).stdout
            t = s.c[k][q - k * K :][: n - len(out)]
            out += t
            q += len(t)
        b[:n] = out
        s.p += n
        return n


def get(f):
    for a in range(3):
        try:
            h = h5py.File(R(B + f), "r")
            la = h["lat"][:]
            lo = h["lon"][:]
            i = np.flatnonzero((la >= 33) & (la <= 43))
            j = np.flatnonzero((lo >= -65) & (lo <= -55))
            s = np.s_[0, i[0] : i[-1] + 1, j[0] : j[-1] + 1]
            v = h["sea_surface_temperature"]
            x = v[s]
            k = v.attrs
            t = np.where(
                x == k["_FillValue"],
                np.nan,
                x * k["scale_factor"] + k["add_offset"] - 273.15,
            )
            q = h["quality_level"][s]
            return f, la[i], lo[j], t, q, v.chunks
        except Exception as e:
            err = e
    return f, repr(err)


if __name__ == "__main__":
    L = subprocess.run(
        ["curl", "-sS", "-m", "60", B], capture_output=True, text=True
    ).stdout
    F = [
        f
        for f in sorted(set(re.findall(r'href="([^"]*nc)"', L)))
        if re.match(sys.argv[1], f)
    ]
    t = time.time()
    out = {}
    with ProcessPoolExecutor(6) as e:
        for r in e.map(get, F):
            if len(r) == 2:
                print(r)
                continue
            f, la, lo, T, q, c = r
            print(
                f[:14],
                ("day" if "_day" in f else "night"),
                T.shape,
                "q>=4 %.2f any %.2f" % ((q >= 4).mean(), np.isfinite(T).mean()),
                np.bincount(q.ravel().clip(0), minlength=6),
                round(time.time() - t),
                flush=True,
            )
            out[f[:8] + ("d" if "_day" in f else "n")] = (T, q)
    np.savez_compressed(
        sys.argv[2],
        lat=la,
        lon=lo,
        **{k + "_t": v[0].astype("f4") for k, v in out.items()},
        **{k + "_q": v[1] for k, v in out.items()},
    )
