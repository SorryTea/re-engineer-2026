"""Tests for the contract adapter in ``roi.detect``."""

from __future__ import annotations

import cv2
import numpy as np

from roi.contracts import MASK_OFF, MASK_ON, DetectionResult, validate_mask_pair
from roi.detect import detect

H, W = 240, 320


def _base_image() -> np.ndarray:
    rng = np.random.default_rng(1)
    img = rng.integers(60, 180, size=(H, W, 3), dtype=np.uint8)
    cv2.rectangle(img, (40, 40), (120, 160), (200, 180, 90), thickness=-1)
    cv2.circle(img, (220, 120), 35, (90, 180, 210), thickness=-1)
    return img


def _valid() -> np.ndarray:
    m = np.full((H, W), MASK_OFF, dtype=np.uint8)
    m[20:-20, 20:-20] = MASK_ON
    return m


def test_identical_images_report_no_change_and_zero_score() -> None:
    img = _base_image()
    result = detect(img, img.copy(), _valid())
    assert isinstance(result, DetectionResult)
    assert result.has_change is False
    assert result.score == 0.0
    validate_mask_pair(result.change_mask, _valid(), (H, W))


def test_localized_edit_sets_has_change_and_positive_score() -> None:
    ref = _base_image()
    qry = ref.copy()
    cv2.rectangle(qry, (160, 60), (200, 110), (255, 255, 255), thickness=-1)
    result = detect(ref, qry, _valid())
    assert result.has_change is True
    assert 0.0 < result.score <= 1.0
    validate_mask_pair(result.change_mask, _valid(), (H, W))


def test_empty_valid_mask_collapses_to_no_change() -> None:
    ref = _base_image()
    qry = ref.copy()
    cv2.rectangle(qry, (160, 60), (200, 110), (255, 255, 255), thickness=-1)
    empty = np.full((H, W), MASK_OFF, dtype=np.uint8)
    result = detect(ref, qry, empty)
    assert result.has_change is False
    assert result.score == 0.0
    assert int(result.change_mask.sum()) == 0


def test_change_mask_is_clipped_to_valid_region() -> None:
    ref = _base_image()
    qry = ref.copy()
    cv2.rectangle(qry, (160, 60), (200, 110), (255, 255, 255), thickness=-1)
    valid = _valid()
    result = detect(ref, qry, valid)
    assert int(((result.change_mask == MASK_ON) & (valid == MASK_OFF)).sum()) == 0
