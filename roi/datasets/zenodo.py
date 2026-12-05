"""Minimal Zenodo REST API client: list record files and download them resumably.

Only the standard library is used. Downloads go to ``<name>.part`` first, resume with an
HTTP ``Range`` request when interrupted, and are renamed only after the MD5 checksum
published by Zenodo matches.
"""

from __future__ import annotations

import hashlib
import json
import os
import sys
import urllib.request
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from urllib.error import HTTPError

ZENODO_API = "https://zenodo.org/api"
MPI_PCB_RECORD_ID = "8213098"
CHUNK_BYTES = 1 << 20
USER_AGENT = "roi-datasets/0.1 (python-urllib)"

ProgressFn = Callable[[int, int], None]


class ChecksumError(RuntimeError):
    """Raised when a downloaded file does not match the published checksum."""


@dataclass(frozen=True)
class RecordFile:
    key: str
    size: int
    checksum: str  # "md5:<hex>" as published by Zenodo, may be empty
    url: str

    @property
    def md5(self) -> str | None:
        algo, _, value = self.checksum.partition(":")
        return value.lower() if algo.lower() == "md5" and value else None


def default_cache_dir() -> Path:
    """Cache outside the repository and outside OneDrive.

    ``ROI_DATA_CACHE`` wins; on Windows ``%LOCALAPPDATA%`` is used because it is never synced
    by OneDrive; elsewhere ``~/.cache``.
    """
    env = os.environ.get("ROI_DATA_CACHE")
    if env:
        return Path(env)
    local = os.environ.get("LOCALAPPDATA")
    if sys.platform.startswith("win") and local:
        return Path(local) / "roi-datasets"
    return Path.home() / ".cache" / "roi-datasets"


class ZenodoClient:
    def __init__(self, api_url: str = ZENODO_API, timeout: float = 60.0) -> None:
        self.api_url = api_url.rstrip("/")
        self.timeout = timeout

    def _open(self, url: str, headers: dict[str, str] | None = None):
        request = urllib.request.Request(url, headers={"User-Agent": USER_AGENT, **(headers or {})})
        return urllib.request.urlopen(request, timeout=self.timeout)  # noqa: S310

    def record(self, record_id: str) -> dict:
        with self._open(f"{self.api_url}/records/{record_id}") as response:
            return json.loads(response.read().decode("utf-8"))

    def list_files(self, record_id: str = MPI_PCB_RECORD_ID) -> list[RecordFile]:
        return parse_record_files(self.record(record_id), self.api_url, record_id)

    def download(
        self,
        file: RecordFile,
        dest_dir: Path,
        progress: ProgressFn | None = None,
    ) -> Path:
        """Download ``file`` into ``dest_dir``; resume a partial download; verify MD5."""
        dest_dir = Path(dest_dir)
        dest_dir.mkdir(parents=True, exist_ok=True)
        final = dest_dir / file.key
        if final.is_file() and final.stat().st_size == file.size:
            verify_md5(final, file.md5)
            return final

        part = dest_dir / f"{file.key}.part"
        have = part.stat().st_size if part.is_file() else 0
        if file.size and have > file.size:
            part.unlink()
            have = 0
        if not file.size or have < file.size:
            headers = {"Range": f"bytes={have}-"} if have else {}
            try:
                response = self._open(file.url, headers)
            except HTTPError as err:
                if err.code != 416:  # 416: range not satisfiable -> file already complete
                    raise
                response = None
            if response is not None:
                with response:
                    resumed = have > 0 and getattr(response, "status", 200) == 206
                    if not resumed:
                        have = 0
                    with part.open("ab" if resumed else "wb") as out:
                        while chunk := response.read(CHUNK_BYTES):
                            out.write(chunk)
                            have += len(chunk)
                            if progress:
                                progress(have, file.size)

        if file.size and part.stat().st_size != file.size:
            raise RuntimeError(
                f"{file.key}: got {part.stat().st_size} of {file.size} bytes; rerun to resume"
            )
        try:
            verify_md5(part, file.md5)
        except ChecksumError:
            part.unlink()
            raise
        part.replace(final)
        return final


def parse_record_files(record: dict, api_url: str, record_id: str) -> list[RecordFile]:
    """Accept both the legacy (``files`` list) and InvenioRDM (``files.entries``) shapes."""
    raw = record.get("files", [])
    if isinstance(raw, dict):
        raw = raw.get("entries", [])
        raw = list(raw.values()) if isinstance(raw, dict) else raw
    files = []
    for item in raw:
        key = item.get("key") or item.get("filename")
        links = item.get("links", {})
        url = (
            links.get("content")
            or links.get("download")
            or links.get("self")
            or f"{api_url}/records/{record_id}/files/{key}/content"
        )
        files.append(
            RecordFile(
                key=key,
                size=int(item.get("size") or item.get("filesize") or 0),
                checksum=str(item.get("checksum", "")),
                url=url,
            )
        )
    return files


def md5_of(path: Path) -> str:
    digest = hashlib.md5()  # noqa: S324 - integrity check against Zenodo's published MD5
    with Path(path).open("rb") as handle:
        while chunk := handle.read(CHUNK_BYTES):
            digest.update(chunk)
    return digest.hexdigest()


def verify_md5(path: Path, expected: str | None) -> None:
    if expected is None:
        return
    actual = md5_of(path)
    if actual != expected:
        raise ChecksumError(f"{Path(path).name}: md5 {actual} != expected {expected}")


def print_progress(done: int, total: int) -> None:
    if total:
        pct = 100.0 * done / total
        print(f"\r  {done / 2**20:,.0f} / {total / 2**20:,.0f} MiB ({pct:5.1f}%)", end="")
        if done >= total:
            print()
