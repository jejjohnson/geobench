"""The download that asks a busy server again."""

from __future__ import annotations

import io
import urllib.error

import pytest

from geobench.core import download as module


def _server(monkeypatch, *answers):
    asked = []

    def urlopen(url, timeout):
        answer = answers[len(asked)]
        asked.append(url)
        if isinstance(answer, int):
            raise urllib.error.HTTPError(url, answer, "", {}, None)
        return io.BytesIO(answer)

    monkeypatch.setattr(module.urllib.request, "urlopen", urlopen)
    return asked


def test_a_busy_server_is_asked_again(monkeypatch):
    asked = _server(monkeypatch, 503, b"tracks")
    assert module.download("https://a.test/file", wait=0.0) == b"tracks"
    assert len(asked) == 2


@pytest.mark.parametrize(("code", "times"), [(404, 1), (503, 3)])
def test_a_wrong_address_fails_at_once_and_a_busy_server_at_last(
    monkeypatch, code, times
):
    asked = _server(monkeypatch, *[code] * 5)
    with pytest.raises(urllib.error.HTTPError):
        module.download("https://a.test/file", tries=3, wait=0.0)
    assert len(asked) == times
