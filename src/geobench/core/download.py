"""A file from a server that is busy now and then."""

from __future__ import annotations

import time
import urllib.error
import urllib.request


def download(url: str, *, tries: int = 4, wait: float = 5.0) -> bytes:
    """What an address answers, asked again when its server is busy.

    Args:
        url: The address.
        tries: How often it is asked at most.
        wait: The time between two tries [s].

    Raises:
        urllib.error.HTTPError: At once if the address is wrong (4xx).
        urllib.error.URLError: If the server never answers.
    """
    for left in reversed(range(tries)):
        try:
            with urllib.request.urlopen(url, timeout=300) as answer:
                return answer.read()
        except (urllib.error.URLError, TimeoutError, ConnectionError) as error:
            # a server that cuts out what is asked is busy now and then (5xx, or
            # silence); an address that is wrong (4xx) stays wrong
            wrong = isinstance(error, urllib.error.HTTPError) and error.code < 500
            if wrong or not left:
                raise
            time.sleep(wait)
    raise AssertionError("unreachable: the last try returns or raises")
