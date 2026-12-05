"""Tests for the physical change detector.

Covers the synthetic scenarios required by the brief:
identical images, a global brightness shift, a localized edit inside the valid
region, the same edit outside the valid region, and an empty valid mask.
"""

from __future__ import annotations

import cv2
import numpy as np
import pytest

from roi.detect import (
    DECISION_DEFECT,
    DECISION_NO_DEFECT,
    DECISION_UNCERTAIN,
    detect_change,
)
from roi.io import DATA_DIR

H, W = 240, 320


def _base_image() -> np.ndarray:
    rng = np.random.default_rng(0)
    img = rng.integers(60, 180, size=(H, W, 3), dtype=np.uint8)
    cv2.rectangle(img, (40, 40), (120, 160), (200, 180, 90), thickness=-1)
    cv2.circle(img, (220, 120), 35, (90, 180, 210), thickness=-1)
    return img


def _full_valid_mask() -> np.ndarray:
    m = np.zeros((H, W), dtype=np.uint8)
    m[20:-20, 20:-20] = 255
    return m


def test_identical_images_report_no_defect() -> None:
    img = _base_image()
    r = detect_change(img, img.copy(), _full_valid_mask())
    assert r.decision == DECISION_NO_DEFECT
    assert r.changed_area_px == 0
    assert set(np.unique(r.change_mask).tolist()).issubset({0, 255})
    assert r.change_mask.shape == (H, W)


def test_global_brightness_shift_is_compensated() -> None:
    img = _base_image()
    shifted = np.clip(img.astype(np.int16) + 35, 0, 255).astype(np.uint8)
    r = detect_change(img, shifted, _full_valid_mask())
    assert r.decision == DECISION_NO_DEFECT, r.reason


def test_localized_edit_inside_valid_region_is_flagged() -> None:
    ref = _base_image()
    qry = ref.copy()
    cv2.rectangle(qry, (160, 60), (200, 110), (255, 255, 255), thickness=-1)
    r = detect_change(ref, qry, _full_valid_mask())
    assert r.decision == DECISION_DEFECT, r.reason
    ys, xs = np.where(r.change_mask > 0)
    assert xs.size > 0
    assert 140 <= xs.mean() <= 220
    assert 50 <= ys.mean() <= 120


def test_edit_outside_valid_region_is_ignored() -> None:
    ref = _base_image()
    qry = ref.copy()
    cv2.rectangle(qry, (0, 0), (18, 18), (10, 10, 10), thickness=-1)
    r = detect_change(ref, qry, _full_valid_mask())
    assert r.decision == DECISION_NO_DEFECT, r.reason
    assert int(r.change_mask[:20, :20].sum()) == 0


def test_empty_valid_mask_is_uncertain() -> None:
    ref = _base_image()
    qry = ref.copy()
    cv2.rectangle(qry, (160, 60), (200, 110), (255, 255, 255), thickness=-1)
    empty = np.zeros((H, W), dtype=np.uint8)
    r = detect_change(ref, qry, empty)
    assert r.decision == DECISION_UNCERTAIN
    assert int(r.change_mask.sum()) == 0


def test_output_mask_matches_query_shape_and_is_binary() -> None:
    img = _base_image()
    r = detect_change(img, img.copy(), _full_valid_mask())
    assert r.change_mask.shape == img.shape[:2]
    assert r.change_mask.dtype == np.uint8
    assert set(np.unique(r.change_mask).tolist()).issubset({0, 255})


def test_mismatched_shapes_raise() -> None:
    img = _base_image()
    bad = img[:, :100]
    with pytest.raises(ValueError):
        detect_change(img, bad, _full_valid_mask())


def test_low_contrast_edit_decision_depends_only_on_peak_floor() -> None:
    """A dim defect (peak residual ~110) must be no_defect at the default floor
    (140), yet still flip to defect when the peak floor is disabled. The change
    mask itself must be identical in both runs."""
    ref = _base_image()
    qry = ref.copy()
    cv2.rectangle(qry, (160, 60), (200, 110), (40, 40, 40), thickness=-1)
    valid = _full_valid_mask()

    default = detect_change(ref, qry, valid)
    assert default.decision == DECISION_NO_DEFECT, default.reason
    assert default.changed_area_px > 0, "mask generation must be unchanged"

    no_floor = detect_change(ref, qry, valid, top_peak_residual=0)
    assert no_floor.decision == DECISION_DEFECT, no_floor.reason

    assert np.array_equal(default.change_mask, no_floor.change_mask), (
        "peak floor must change the decision only, not the generated mask"
    )


DATASET = DATA_DIR  # team-standard dataset location, see roi/io.py


@pytest.mark.skipif(not DATASET.exists(), reason="MPI-PCB sample data not present")
def test_self_pair_on_real_image_reports_no_defect() -> None:
    """Feeding the same query as both reference and query must yield no_defect.

    This exercises the full pipeline on a real 2048x1408 PCB image without
    depending on the (not-yet-implemented) alignment module.
    """
    q = cv2.imread(str(DATASET / "pairs/roi_p_001/query.jpg"))
    v = cv2.imread(str(DATASET / "ground_truth/roi_p_001/valid_mask.png"), cv2.IMREAD_GRAYSCALE)
    assert q is not None and v is not None
    r = detect_change(q, q.copy(), v)
    assert r.decision == DECISION_NO_DEFECT, r.reason
    assert r.changed_area_px == 0
