"""Read single files out of a remote zip archive with HTTP Range requests.

``RangeFile`` is a seekable, read-only file object backed by ``Range: bytes=a-b`` requests,
so :class:`zipfile.ZipFile` can list the archive (it only reads the central directory at
the end) and decompress chosen members without downloading the whole 5.5 GB archive.
This works only if the server answers ``206 Partial Content``; :func:`probe_range` checks.
"""

from __future__ import annotations

import http.client
import io
import re
import time
import urllib.error
import urllib.request
from collections import OrderedDict
from dataclasses import dataclass

USER_AGENT = "roi-datasets/0.2 (python-urllib)"
RETRYABLE = (
    ConnectionError,  # includes ConnectionResetError (WinError 10054)
    TimeoutError,
    urllib.error.URLError,
    http.client.HTTPException,  # IncompleteRead, RemoteDisconnected
    OSError,
)
_CONTENT_RANGE = re.compile(r"bytes (\d+)-(\d+)/(\d+|\*)")


class RangeNotSupportedError(RuntimeError):
    """The server ignored the Range header (answered 200 with the whole file)."""


@dataclass(frozen=True)
class RangeProbe:
    url: str  # final URL after redirects
    status: int
    supports_ranges: bool
    size: int | None
    accept_ranges: str
    content_range: str


def _request(url: str, start: int, end: int, timeout: float):
    req = urllib.request.Request(
        url, headers={"User-Agent": USER_AGENT, "Range": f"bytes={start}-{end}"}
    )
    return urllib.request.urlopen(req, timeout=timeout)  # noqa: S310


def probe_range(url: str, timeout: float = 30.0) -> RangeProbe:
    """Ask for the first 1 KiB. Reads at most that much even if the server ignores Range."""
    with _request(url, 0, 1023, timeout) as response:
        status = getattr(response, "status", 200)
        content_range = response.headers.get("Content-Range", "") or ""
        accept = response.headers.get("Accept-Ranges", "") or ""
        size = None
        match = _CONTENT_RANGE.match(content_range)
        if match and match.group(3) != "*":
            size = int(match.group(3))
        elif status == 200 and response.headers.get("Content-Length"):
            size = int(response.headers["Content-Length"])
        response.read(1024)
        return RangeProbe(
            url=response.geturl(),
            status=status,
            supports_ranges=status == 206,
            size=size,
            accept_ranges=accept,
            content_range=content_range,
        )


class RangeFile(io.RawIOBase):
    """Seekable read-only view of a remote file; blocks are fetched on demand and kept in LRU."""

    def __init__(
        self,
        url: str,
        size: int,
        *,
        block_size: int = 4 << 20,
        max_blocks: int = 16,
        timeout: float = 60.0,
        retries: int = 6,
        backoff: float = 2.0,
        sleep=time.sleep,
    ) -> None:
        super().__init__()
        self.url = url
        self.size = size
        self.block_size = block_size
        self.max_blocks = max_blocks
        self.timeout = timeout
        self.retries = retries
        self.backoff = backoff
        self._sleep = sleep
        self.pos = 0
        self.retried = 0
        self.bytes_fetched = 0
        self.requests = 0
        self._blocks: OrderedDict[int, bytes] = OrderedDict()

    def readable(self) -> bool:
        return True

    def seekable(self) -> bool:
        return True

    def tell(self) -> int:
        return self.pos

    def seek(self, offset: int, whence: int = io.SEEK_SET) -> int:
        if whence == io.SEEK_SET:
            self.pos = offset
        elif whence == io.SEEK_CUR:
            self.pos += offset
        elif whence == io.SEEK_END:
            self.pos = self.size + offset
        else:
            raise ValueError(f"bad whence {whence}")
        self.pos = max(0, self.pos)
        return self.pos

    def readinto(self, buffer) -> int:
        view = memoryview(buffer).cast("B")
        want = min(len(view), max(0, self.size - self.pos))
        done = 0
        while done < want:
            index, offset = divmod(self.pos, self.block_size)
            block = self._block(index)
            n = min(want - done, len(block) - offset)
            view[done : done + n] = block[offset : offset + n]
            done += n
            self.pos += n
        return done

    def _block(self, index: int) -> bytes:
        if index in self._blocks:
            self._blocks.move_to_end(index)
            return self._blocks[index]
        start = index * self.block_size
        end = min(self.size, start + self.block_size) - 1
        data = self._fetch(start, end)
        self.bytes_fetched += len(data)
        self.requests += 1
        self._blocks[index] = data
        if len(self._blocks) > self.max_blocks:
            self._blocks.popitem(last=False)
        return data

    def _fetch(self, start: int, end: int) -> bytes:
        """One Range request; connection drops and short reads are retried with backoff."""
        for attempt in range(self.retries + 1):
            try:
                with _request(self.url, start, end, self.timeout) as response:
                    if getattr(response, "status", 200) != 206:
                        raise RangeNotSupportedError(f"{self.url} ignored the Range header")
                    data = response.read()
                if len(data) != end - start + 1:
                    raise OSError(f"short read: {len(data)} of {end - start + 1} bytes at {start}")
                return data
            except RangeNotSupportedError:
                raise
            except urllib.error.HTTPError as err:
                if err.code < 500 and err.code != 429:
                    raise
                last = err
            except RETRYABLE as err:
                last = err
            if attempt < self.retries:
                delay = min(60.0, self.backoff * 2**attempt)
                print(
                    f"  network error ({last}); retry {attempt + 1}/{self.retries} in {delay:.0f} s"
                )
                self.retried += 1
                self._sleep(delay)
        raise ConnectionError(f"giving up after {self.retries} retries: {last}") from last
