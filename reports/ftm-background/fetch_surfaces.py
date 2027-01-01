"""Spectra of real surfaces, measured on the ground and in the lab: the streets and roofs of Santa Barbara, and the soils, rocks and plants that EMIT's own processing uses. Not a stage: `data.dvc` holds what it wrote."""

import hashlib
import io
import tarfile
from urllib.request import urlopen

import numpy as np
from light import HERE

from geobench.tutorials.settings import read_settings


CONFIG = read_settings(__file__)
NM = np.arange(350, 2501)


def checked(url, sha256):
    """The bytes behind an address, if they are the ones that were checked."""
    data = urlopen(url, timeout=120).read()
    if hashlib.sha256(data).hexdigest() != sha256:
        raise ValueError(f"{url} is not the file that was checked")
    return data


if __name__ == "__main__":
    spectra, kind = [], []
    release = CONFIG["release"]
    with tarfile.open(fileobj=io.BytesIO(checked(release["url"], release["sha256"]))) as files:
        raw = {"city": files.extractfile(release["city"]).read()}
    for name, file in CONFIG["emit"]["files"].items():
        raw[name] = checked(CONFIG["emit"]["url"] + file["name"], file["sha256"])
    for name, data in raw.items():
        table = np.frombuffer(data, "<f4").reshape(-1, len(NM))
        spectra.append(table[:, :: CONFIG["step"]])
        kind += [name] * len(table)
        print(name, len(table), "spectra")
    (HERE / "data").mkdir(exist_ok=True)
    np.savez_compressed(HERE / "data/surfaces.npz", nm=NM[:: CONFIG["step"]], spectra=np.concatenate(spectra).astype("f4"), kind=np.array(kind))
