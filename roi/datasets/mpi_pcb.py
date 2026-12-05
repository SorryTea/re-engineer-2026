"""MPI-PCB source images: index the archive and read members from zip, folder or cache.

The archive follows the MVTec-AD layout, roughly::

    <root>/train/good/*.jpg                    clean board
    <root>/test/good/*.jpg                     clean board
    <root>/test/<defect>/*.jpg                 board with a manual modification
    <root>/ground_truth/<defect>/*_mask.png    mask of the modification

Folder names are not hard-coded: an image is ``good`` when a folder on its path is called
``good``; any other image outside ``ground_truth`` is ``defect`` if a mask with the same stem
(with or without ``_mask``) exists under ``ground_truth``.

Stores:
- :class:`ArchiveStore` reads a local zip, a remote zip (``RangeFile``) or a folder;
- :class:`CachedStore` keeps every member it reads in a local folder and can run with no
  source at all (offline), verifying the CRC-32 recorded in the manifest.
"""

from __future__ import annotations

import re
import zipfile
import zlib
from collections import Counter
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from typing import BinaryIO

import cv2
import numpy as np

IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}
GOOD = "good"
DEFECT = "defect"
_REDUCED_COLOR = {
    1: cv2.IMREAD_COLOR,
    2: cv2.IMREAD_REDUCED_COLOR_2,
    4: cv2.IMREAD_REDUCED_COLOR_4,
    8: cv2.IMREAD_REDUCED_COLOR_8,
}


class OfflineError(FileNotFoundError):
    """A member is not in the cache and no network source was given."""


class IntegrityError(ValueError):
    """A cached member does not match the CRC-32 recorded in the manifest."""


@dataclass(frozen=True)
class SourceImage:
    key: str  # path inside the archive, POSIX style; unique and stable
    kind: str  # GOOD or DEFECT
    category: str  # parent folder name, e.g. "good" or the defect type
    mask_key: str | None = None


@dataclass(frozen=True)
class MemberInfo:
    key: str
    compressed_size: int
    size: int
    crc32: int


class _Decoding:
    def read_bytes(self, key: str) -> bytes:  # pragma: no cover - interface
        raise NotImplementedError

    def read_image(self, key: str, reduce: int = 1) -> np.ndarray:
        """Decode a colour image; ``reduce`` in {1, 2, 4, 8} decodes JPEGs at lower size."""
        flags = _REDUCED_COLOR.get(reduce)
        if flags is None:
            raise ValueError(f"reduce must be one of {sorted(_REDUCED_COLOR)}")
        return _decode(self.read_bytes(key), flags, key)

    def read_mask(self, key: str) -> np.ndarray:
        # MPI-PCB source defect annotations encode the defect as BLACK; invert to our
        # project convention (defect=255, background=0). Thresholding also absorbs
        # JPEG compression noise.
        mask = _decode(self.read_bytes(key), cv2.IMREAD_GRAYSCALE, key)
        return np.where(mask < 128, 255, 0).astype(np.uint8)


class ArchiveStore(_Decoding):
    """Members of a zip (path or seekable file object, e.g. ``RangeFile``) or of a folder."""

    def __init__(self, source: Path | BinaryIO) -> None:
        self._dir: Path | None = None
        self._zip: zipfile.ZipFile | None = None
        if isinstance(source, (str, Path)) and Path(source).is_dir():
            self._dir = Path(source)
        else:
            self._zip = zipfile.ZipFile(source)

    def close(self) -> None:
        if self._zip is not None:
            self._zip.close()

    def __enter__(self) -> ArchiveStore:
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()

    def members(self) -> dict[str, MemberInfo]:
        if self._zip is not None:
            infos = [
                MemberInfo(i.filename, i.compress_size, i.file_size, i.CRC)
                for i in self._zip.infolist()
                if not i.is_dir()
            ]
        else:
            infos = []
            for p in self._dir.rglob("*"):
                if p.is_file():
                    data = p.read_bytes()
                    key = p.relative_to(self._dir).as_posix()
                    infos.append(MemberInfo(key, len(data), len(data), zlib.crc32(data)))
        return {i.key: i for i in sorted(infos, key=lambda i: i.key) if not _is_junk(i.key)}

    def keys(self) -> list[str]:
        return list(self.members())

    def read_bytes(self, key: str) -> bytes:
        if self._zip is not None:
            return self._zip.read(key)  # zipfile checks the member CRC-32
        return (self._dir / key).read_bytes()


class CachedStore(_Decoding):
    """Read-through cache of archive members on local disk.

    With ``source=None`` the store is offline: a missing member raises :class:`OfflineError`.
    ``crc32`` maps keys to expected CRC-32 values (from the manifest) for cache verification.
    """

    def __init__(
        self,
        cache_dir: Path,
        source: ArchiveStore | None = None,
        crc32: dict[str, int] | None = None,
    ) -> None:
        self.cache_dir = Path(cache_dir)
        self.source = source
        self.crc32 = crc32 or {}
        self.hits = 0
        self.misses = 0
        self.last_hit = False
        self.bytes_fetched = 0

    def path_for(self, key: str) -> Path:
        parts = PurePosixPath(key).parts
        if any(p in ("..", "") for p in parts) or PurePosixPath(key).is_absolute():
            raise ValueError(f"unsafe member path {key!r}")
        return self.cache_dir.joinpath(*parts)

    def read_bytes(self, key: str) -> bytes:
        path = self.path_for(key)
        if path.is_file():
            data = path.read_bytes()
            if self.source is None or self._ok(key, data):
                self._check(key, data)  # offline: a bad file is an error
                self.hits += 1
                self.last_hit = True
                return data
            print(f"  cached {key} is corrupt (CRC-32 mismatch); fetching it again")
            path.unlink()
        if self.source is None:
            raise OfflineError(f"{key} is not cached in {self.cache_dir} (offline mode)")
        data = self.source.read_bytes(key)
        self._check(key, data)
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_name(path.name + ".tmp")
        tmp.write_bytes(data)
        tmp.replace(path)
        self.misses += 1
        self.last_hit = False
        self.bytes_fetched += len(data)
        return data

    def _ok(self, key: str, data: bytes) -> bool:
        expected = self.crc32.get(key)
        return expected is None or zlib.crc32(data) == expected

    def _check(self, key: str, data: bytes) -> None:
        if not self._ok(key, data):
            raise IntegrityError(f"{key}: CRC-32 mismatch; delete it from {self.cache_dir}")


def _decode(data: bytes, flags: int, key: str) -> np.ndarray:
    image = cv2.imdecode(np.frombuffer(data, dtype=np.uint8), flags)
    if image is None:
        raise ValueError(f"could not decode {key}")
    return image


def _is_junk(name: str) -> bool:
    parts = PurePosixPath(name).parts
    return any(p == "__MACOSX" or p.startswith(".") for p in parts)


_MASK_SUFFIX = re.compile(r"[ _.-]*(mask|gt|label|seg)[ _-]*\d*$", re.IGNORECASE)
_IMAGE_EXT = re.compile(r"\.(jpe?g|png|bmp|tiff?)$", re.IGNORECASE)
_DIGITS = re.compile(r"(\d+)(?!.*\d)")


def _norm_stem(stem: str) -> str:
    """``IMG_0001.JPG_mask2`` and ``IMG_0001.JPG`` (from ``IMG_0001.JPG.jpg``) -> ``img_0001``."""
    stem = _MASK_SUFFIX.sub("", stem)
    while _IMAGE_EXT.search(stem):
        stem = _IMAGE_EXT.sub("", stem)
    return stem.lower().strip("_- .")


def _number(stem: str) -> int | None:
    match = _DIGITS.search(_norm_stem(stem))
    return int(match.group(1)) if match else None


def _mask_rank(key: str) -> tuple[int, int, str]:
    """Prefer files called *mask*, then lossless formats, then the shortest name."""
    path = PurePosixPath(key)
    lossless = path.suffix.lower() in {".png", ".bmp", ".tif", ".tiff"}
    return (0 if "mask" in path.stem.lower() else 1, 0 if lossless else 1, key)


def index_images(keys: list[str]) -> list[SourceImage]:
    """Classify keys into good and defect images and attach defect masks.

    A mask matches an image when they share the defect folder name and either the
    normalized stem (``0007`` == ``0007_mask``) or the last number in the name (``7`` ==
    ``0007``). If several masks match one image, files named ``*mask*`` and lossless
    formats win.
    """
    images = [k for k in keys if PurePosixPath(k).suffix.lower() in IMAGE_SUFFIXES]
    by_stem: dict[tuple[str, str], list[str]] = {}
    by_number: dict[tuple[str, int], list[str]] = {}
    for key in images:
        path = PurePosixPath(key)
        if "ground_truth" not in (p.lower() for p in path.parts):
            continue
        folder = path.parent.name.lower()
        by_stem.setdefault((folder, _norm_stem(path.stem)), []).append(key)
        number = _number(path.stem)
        if number is not None:
            by_number.setdefault((folder, number), []).append(key)

    out = []
    for key in images:
        path = PurePosixPath(key)
        lowered = [p.lower() for p in path.parts]
        if "ground_truth" in lowered:
            continue
        category = path.parent.name
        if GOOD in lowered[:-1]:
            out.append(SourceImage(key=key, kind=GOOD, category=category))
            continue
        folder = category.lower()
        candidates = by_stem.get((folder, _norm_stem(path.stem)))
        number = _number(path.stem)
        if not candidates and number is not None:
            candidates = by_number.get((folder, number))
        if candidates:
            mask_key = min(candidates, key=_mask_rank)
            out.append(SourceImage(key=key, kind=DEFECT, category=category, mask_key=mask_key))
    return out


def summarize(sources: list[SourceImage], members: dict[str, MemberInfo]) -> str:
    kinds = Counter(s.kind for s in sources)
    cats = Counter(s.category for s in sources if s.kind == DEFECT)
    top = Counter(str(PurePosixPath(k).parent) for k in members).most_common(12)
    sizes = [members[s.key].compressed_size for s in sources if s.key in members]
    mean_mb = (sum(sizes) / len(sizes) / 2**20) if sizes else 0.0
    lines = [
        f"files: {len(members)}; good images: {kinds[GOOD]}; "
        f"defect images with mask: {kinds[DEFECT]}",
        "defect categories: " + (", ".join(f"{c}={n}" for c, n in sorted(cats.items())) or "-"),
        f"mean compressed image size: {mean_mb:.2f} MiB",
        "largest folders (first names):",
    ]
    for folder, n in top:
        names = sorted(
            PurePosixPath(k).name for k in members if str(PurePosixPath(k).parent) == folder
        )
        lines.append(f"  {n:6d}  {folder}  [{', '.join(names[:4])}{', ...' if n > 4 else ''}]")
    matched = {s.key for s in sources}
    unmatched = [
        k
        for k in members
        if PurePosixPath(k).suffix.lower() in IMAGE_SUFFIXES
        and k not in matched
        and not {"ground_truth", GOOD} & {p.lower() for p in PurePosixPath(k).parts}
    ]
    if unmatched:
        lines.append(
            f"  WARNING: {len(unmatched)} defect images without a mask, e.g. {unmatched[:3]}"
        )
    pairs = [s for s in sources if s.kind == DEFECT][:3]
    lines += [f"  defect {s.key} -> mask {s.mask_key}" for s in pairs]
    return "\n".join(lines)
