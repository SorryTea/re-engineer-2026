"""Find MPI-PCB photographs that are (augmented copies of) the hackathon test images.

Thumbnails are high-passed (smooth lighting removed) and flat areas are masked out (black
borders, gray occluders). Test queries are warped back onto their reference first. Measured
on the 16 hackathon pairs: augmented copies of the same photograph score >= 0.91, different
photographs of the board <= 0.80, so the default threshold is 0.88.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

THUMB_SIZE = (256, 176)
DEFAULT_THRESHOLD = 0.88


@dataclass(frozen=True)
class Thumb:
    """High-passed gray thumbnail plus the pixels that carry real image content."""

    values: np.ndarray
    mask: np.ndarray


def thumbnail(image: np.ndarray, support: np.ndarray | None = None) -> Thumb:
    """Thumbnail for overlap search; flat areas (borders, gray occluders) are masked out."""
    gray = image if image.ndim == 2 else cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    small = cv2.resize(gray, THUMB_SIZE, interpolation=cv2.INTER_AREA).astype(np.float32)
    high = small - cv2.GaussianBlur(small, (0, 0), 8)  # drop smooth lighting differences
    local_std = np.sqrt(np.maximum(cv2.blur(high * high, (5, 5)), 0))
    mask = local_std > 1.0
    if support is not None:
        sup = cv2.resize(support, THUMB_SIZE, interpolation=cv2.INTER_NEAREST) > 0
        mask &= cv2.erode(sup.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
    return Thumb(values=high, mask=mask)


def similarity(a: Thumb, b: Thumb, min_overlap: float = 0.3) -> float:
    """Normalized cross-correlation over the pixels both thumbnails support."""
    m = a.mask & b.mask
    if m.mean() < min_overlap:
        return 0.0
    x = a.values[m] - a.values[m].mean()
    y = b.values[m] - b.values[m].mean()
    den = float(np.sqrt((x * x).sum() * (y * y).sum()))
    return float((x * y).sum() / den) if den > 0 else 0.0


def unwarp_to(
    reference: np.ndarray, query: np.ndarray, work_width: int = 1024
) -> tuple[np.ndarray, np.ndarray]:
    """Warp ``query`` into the frame of ``reference`` (SIFT + RANSAC on a downscaled copy).

    Returns the warped image and its support mask (255 where the query covers the frame).
    """
    h, w = reference.shape[:2]
    full = np.full(query.shape[:2], 255, np.uint8)
    scale = work_width / reference.shape[1]
    ref_s = cv2.resize(cv2.cvtColor(reference, cv2.COLOR_BGR2GRAY), None, fx=scale, fy=scale)
    qry_s = cv2.resize(cv2.cvtColor(query, cv2.COLOR_BGR2GRAY), None, fx=scale, fy=scale)
    sift = cv2.SIFT_create(4000)
    kq, dq = sift.detectAndCompute(qry_s, None)
    kr, dr = sift.detectAndCompute(ref_s, None)
    if dq is None or dr is None:
        return query, full
    matches = cv2.BFMatcher().knnMatch(dq, dr, k=2)
    good = [m for m, n in (p for p in matches if len(p) == 2) if m.distance < 0.75 * n.distance]
    if len(good) < 12:
        return query, full
    src = np.float32([kq[m.queryIdx].pt for m in good]) / scale
    dst = np.float32([kr[m.trainIdx].pt for m in good]) / scale
    homography, _ = cv2.findHomography(src, dst, cv2.RANSAC, 4.0)
    if homography is None:
        return query, full
    warped = cv2.warpPerspective(query, homography, (w, h))
    support = cv2.warpPerspective(full, homography, (w, h), flags=cv2.INTER_NEAREST)
    return warped, support


def thumbnails_of_test_pairs(test_inputs: Path) -> dict[str, Thumb]:
    """Thumbnails of every test reference and of every test query warped onto its reference."""
    from roi.io import load_pairs, read_image

    thumbs = {}
    for pair in load_pairs(test_inputs):
        ref = read_image(pair.reference)
        thumbs[f"{pair.id}/reference"] = thumbnail(ref)
        thumbs[f"{pair.id}/query"] = thumbnail(*unwarp_to(ref, read_image(pair.query)))
    return thumbs


def find_overlaps(
    store,
    sources,
    test_thumbs: dict[str, np.ndarray],
    threshold: float,
    log=print,
) -> tuple[set[str], list[dict]]:
    """Return keys too similar to any test image, plus a report of the nearest match each."""
    if not test_thumbs:
        return set(), []
    excluded, report = set(), []
    for n, src in enumerate(sources, 1):
        thumb = thumbnail(store.read_image(src.key, reduce=4))
        sims = {name: similarity(thumb, t) for name, t in test_thumbs.items()}
        best = max(sims, key=sims.get)
        row = {"key": src.key, "kind": src.kind, "nearest": best, "ncc": sims[best]}
        report.append(row)
        if row["ncc"] >= threshold:
            excluded.add(src.key)
        cached = "cache" if getattr(store, "last_hit", False) else "fetched"
        log(f"  {n}/{len(sources)} {src.key} ({cached}) ncc={row['ncc']:.2f}")
    return excluded, report
