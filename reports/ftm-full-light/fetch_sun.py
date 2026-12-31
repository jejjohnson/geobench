"""The spectrum of the Sun above the air and the noise of EMIT's detector, out of the
release of isofit, the open code that turns EMIT's pictures into reflectance. Not a
stage: `data.dvc` holds what it wrote."""

import hashlib
import io
import tarfile
from urllib.request import urlopen

import numpy as np
from air import HERE

from geobench.tutorials.settings import read_settings


CONFIG = read_settings(__file__)

if __name__ == "__main__":
    packed = urlopen(CONFIG["release"], timeout=120).read()
    if hashlib.sha256(packed).hexdigest() != CONFIG["sha256"]:
        raise ValueError("the release is not the one that was checked")
    with tarfile.open(fileobj=io.BytesIO(packed)) as release:
        read = lambda name: np.genfromtxt(
            io.BytesIO(release.extractfile(f"{CONFIG['folder']}/{name}").read())
        )
        sun, noise = read("kurucz_0.1nm.dat"), read("emit_noise.txt")
    low, high = CONFIG["range"]
    sun = sun[(sun[:, 0] >= low) & (sun[:, 0] <= high)]
    # nm, W m-2 nm-1; and nm, a, b, c of noise = |a √(b + light) + c| in µW cm-2 nm-1
    # sr-1
    np.savez_compressed(
        HERE / "data/sun.npz", nm=sun[:, 0], w=sun[:, 1] * 1e-3, emit=noise[:, :4]
    )
    print(len(sun), "wavelengths of the Sun,", len(noise), "channels of EMIT")
