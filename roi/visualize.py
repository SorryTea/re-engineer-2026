"""Overlays for humans: detected change in red, excluded areas dimmed, verdict in a header.

Overlays are rendered from the saved masks, so they always show exactly what was scored.
"""

import logging
from collections.abc import Iterable
from pathlib import Path

import cv2
import numpy as np

from roi.contracts import MASK_OFF, MASK_ON, AlignStatus
from roi.io import PairInput, PairRecord, read_image, read_mask

OVERLAY_FILENAME = "overlay.jpg"
JPEG_QUALITY = 90

CHANGE_COLOR = (0, 0, 255)  # BGR red
CHANGE_ALPHA = 0.45
EXCLUDED_BRIGHTNESS = 0.35
HEADER_BACKGROUND = (30, 30, 30)
HEADER_ALPHA = 0.75
TEXT_COLOR = (255, 255, 255)
STATUS_COLORS = {
    AlignStatus.OK: (80, 175, 76),
    AlignStatus.UNCERTAIN: (0, 165, 255),
    AlignStatus.FAILED: (160, 160, 160),
}
MIN_HEADER_PX = 24
HEADER_HEIGHT_RATIO = 0.035
CONTOUR_WIDTH_DIVISOR = 400

logger = logging.getLogger(__name__)


def render_overlay(
    query: np.ndarray, change_mask: np.ndarray, valid_mask: np.ndarray, record: PairRecord
) -> np.ndarray:
    """Return a new BGR image of ``query`` annotated with the masks and the pair verdict."""
    shaded = query.astype(np.float32)
    shaded[valid_mask == MASK_OFF] *= EXCLUDED_BRIGHTNESS
    changed = change_mask == MASK_ON
    shaded[changed] = (1 - CHANGE_ALPHA) * shaded[changed] + CHANGE_ALPHA * np.float32(CHANGE_COLOR)
    overlay = shaded.astype(np.uint8)

    width = overlay.shape[1]
    contours, _ = cv2.findContours(change_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(overlay, contours, -1, CHANGE_COLOR, max(2, width // CONTOUR_WIDTH_DIVISOR))
    _draw_header(overlay, record)
    return overlay


def _draw_header(overlay: np.ndarray, record: PairRecord) -> None:
    height, width = overlay.shape[:2]
    bar = min(height, max(MIN_HEADER_PX, int(width * HEADER_HEIGHT_RATIO)))
    background = np.full_like(overlay[:bar], HEADER_BACKGROUND)
    overlay[:bar] = cv2.addWeighted(background, HEADER_ALPHA, overlay[:bar], 1 - HEADER_ALPHA, 0)

    font, scale, thickness = cv2.FONT_HERSHEY_SIMPLEX, bar / 40, max(1, bar // 20)
    baseline_y = int(bar * 0.7)
    verdict = "CHANGE DETECTED" if record.has_change else "NO CHANGE"
    cv2.putText(
        overlay, f"{record.id}  {verdict}", (bar // 3, baseline_y), font, scale, TEXT_COLOR,
        thickness, cv2.LINE_AA,
    )  # fmt: skip
    status = f"status: {record.status.value}"
    (text_width, _), _ = cv2.getTextSize(status, font, scale, thickness)
    cv2.putText(
        overlay, status, (width - text_width - bar // 3, baseline_y), font, scale,
        STATUS_COLORS[record.status], thickness, cv2.LINE_AA,
    )  # fmt: skip


def write_overlays(
    out_dir: Path, pairs: Iterable[PairInput], records: Iterable[PairRecord]
) -> tuple[Path, ...]:
    """Render ``<out_dir>/<id>/overlay.jpg`` for every record that has saved masks."""
    queries = {pair.id: pair.query for pair in pairs}
    written = []
    for record in records:
        if not record.change_mask:
            continue
        try:
            written.append(_write_overlay(Path(out_dir), queries[record.id], record))
        except (OSError, ValueError, KeyError):
            logger.exception("pair %s: could not render overlay", record.id)
    return tuple(written)


def _write_overlay(out_dir: Path, query_path: Path, record: PairRecord) -> Path:
    overlay = render_overlay(
        read_image(query_path),
        read_mask(out_dir / record.change_mask),
        read_mask(out_dir / record.valid_mask),
        record,
    )
    path = out_dir / record.id / OVERLAY_FILENAME
    if not cv2.imwrite(str(path), overlay, [cv2.IMWRITE_JPEG_QUALITY, JPEG_QUALITY]):
        raise OSError(f"could not write overlay: {path}")
    return path
