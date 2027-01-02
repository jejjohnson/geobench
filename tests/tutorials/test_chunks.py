"""A chunk of a file on a server: only its bytes are asked for, then unpacked."""

from __future__ import annotations

import io
import zlib

import numpy as np
import pytest

from geobench.tutorials import chunks


@pytest.mark.parametrize("shuffled", [False, True])
def test_a_chunk_comes_back_as_it_was_written(monkeypatch, shuffled) -> None:
    field = np.arange(24, dtype="<f4").reshape(2, 3, 4) / 7
    raw = field.tobytes()
    if shuffled:
        raw = np.frombuffer(raw, "u1").reshape(-1, 4).T.tobytes()
    packed = zlib.compress(raw)
    file, asked = b"head" + packed + b"tail", []

    def answer(request, timeout):
        asked.append(request.get_header("Range"))
        if len(asked) == 1:
            raise TimeoutError
        first, last = map(int, asked[-1].removeprefix("bytes=").split("-"))
        return io.BytesIO(file[first : last + 1])

    monkeypatch.setattr(chunks.urllib.request, "urlopen", answer)
    got = chunks.read_chunk("http://x", 4, len(packed), (2, 3, 4), shuffled=shuffled)
    np.testing.assert_array_equal(got, field)
    assert asked == [f"bytes=4-{3 + len(packed)}"] * 2


def test_a_server_that_ignores_the_range_is_an_error(monkeypatch) -> None:
    monkeypatch.setattr(
        chunks.urllib.request, "urlopen", lambda *_, **__: io.BytesIO(b"the whole file")
    )
    with pytest.raises(OSError, match="bytes 2 to 4"):
        chunks.read_bytes("http://x", 2, 3, tries=2)
