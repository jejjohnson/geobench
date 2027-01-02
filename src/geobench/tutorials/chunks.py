"""One chunk of a large array file (HDF5, NetCDF-4) on a server, without the rest."""

from __future__ import annotations

import urllib.error
import urllib.request
import zlib

import numpy as np
from jaxtyping import Float


def read_bytes(url: str, start: int, size: int, *, tries: int = 5) -> bytes:
    """Some bytes of a file on a server, asked again when it doesn't send them.

    Args:
        url: The address.
        start: The first byte.
        size: How many bytes.
        tries: How often it is asked at most.

    Raises:
        OSError: If the server never sends exactly these bytes.
    """
    asked = urllib.request.Request(
        url, headers={"Range": f"bytes={start}-{start + size - 1}"}
    )
    for _ in range(tries):
        try:
            with urllib.request.urlopen(asked, timeout=90) as answer:
                got = answer.read(size + 1)
        except (OSError, urllib.error.URLError):
            continue
        if len(got) == size:
            return got
    raise OSError(f"{url} did not send its bytes {start} to {start + size - 1}")


def read_chunk(
    url: str, start: int, size: int, shape: tuple[int, ...], *, shuffled: bool
) -> Float[np.ndarray, "..."]:
    """One chunk of 32-bit floats, packed with zlib.

    Args:
        url: The address of the file.
        start: Where the chunk starts in the file (h5py: `byte_offset`).
        size: The packed chunk's bytes.
        shape: The chunk's shape.
        shuffled: Whether the bytes of the numbers were sorted by place first.
    """
    block = zlib.decompress(read_bytes(url, start, size))
    if shuffled:
        block = np.frombuffer(block, "u1").reshape(4, -1).T.tobytes()
    return np.frombuffer(block, "<f4").reshape(shape)
