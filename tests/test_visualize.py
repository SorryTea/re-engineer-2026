"""Verify overlay rendering: changes highlighted, excluded areas dimmed, input untouched."""

from pathlib import Path

import cv2
import numpy as np

from roi.contracts import MASK_OFF, MASK_ON, AlignStatus
from roi.io import PairInput, PairRecord, save_pair_masks
from roi.visualize import OVERLAY_FILENAME, render_overlay, write_overlays

SHAPE = (200, 300)
GRAY = 120


def make_record(pair_id: str = "roi_p_001", **overrides: object) -> PairRecord:
    fields = {
        "id": pair_id,
        "has_change": True,
        "status": AlignStatus.OK,
        "score": 0.1,
        "change_mask": f"{pair_id}/change_mask.png",
        "valid_mask": f"{pair_id}/valid_mask.png",
    }
    return PairRecord(**{**fields, **overrides})


def make_masks() -> tuple[np.ndarray, np.ndarray]:
    valid = np.full(SHAPE, MASK_ON, dtype=np.uint8)
    valid[:, :50] = MASK_OFF
    change = np.full(SHAPE, MASK_OFF, dtype=np.uint8)
    change[120:170, 150:220] = MASK_ON
    return change, valid


def test_render_overlay_highlights_change_and_dims_excluded_area() -> None:
    query = np.full((*SHAPE, 3), GRAY, dtype=np.uint8)
    change, valid = make_masks()

    overlay = render_overlay(query, change, valid, make_record())

    assert overlay.shape == query.shape
    blue, green, red = overlay[145, 185].astype(int)
    assert red > GRAY and red > blue and red > green
    assert (overlay[150:, 10] < GRAY).all()
    assert (overlay[150:, 100] == GRAY).all()
    assert (query == GRAY).all()


def test_write_overlays_writes_one_image_per_pair_with_masks(tmp_path: Path) -> None:
    query_path = tmp_path / "query.png"
    cv2.imwrite(str(query_path), np.full((*SHAPE, 3), GRAY, dtype=np.uint8))
    change, valid = make_masks()
    save_pair_masks(tmp_path, "roi_p_001", change, valid, SHAPE)
    pairs = [
        PairInput("roi_p_001", tmp_path / "ref.png", query_path),
        PairInput("roi_p_002", tmp_path / "ref.png", tmp_path / "missing.png"),
    ]
    records = [
        make_record("roi_p_001"),
        make_record("roi_p_002", status=AlignStatus.FAILED, change_mask="", valid_mask=""),
    ]

    written = write_overlays(tmp_path, pairs, records)

    assert written == (tmp_path / "roi_p_001" / OVERLAY_FILENAME,)
    assert cv2.imread(str(written[0])).shape == (*SHAPE, 3)
