"""Unit tests for evaluate_verify.

Cover the veto semantics (preserve non-defect baseline, veto the driving
candidate of a defect baseline, handle missing fields literally) and the
bbox-overlap helper.
"""

from __future__ import annotations

import numpy as np

from evaluate_verify import _driver, _overlap, _veto_label


def test_overlap_none_mask_is_zero() -> None:
    assert _overlap(None, (0, 0, 10, 10)) == 0


def test_overlap_counts_pixels_inside_bbox() -> None:
    mask = np.zeros((100, 200), dtype=np.uint8)
    mask[20:40, 30:60] = 255  # 20x30 = 600 defect pixels
    assert _overlap(mask, (0, 0, 10, 10)) == 0
    assert _overlap(mask, (30, 20, 30, 20)) == 600
    assert _overlap(mask, (40, 25, 10, 10)) == 100


def test_overlap_empty_slice_is_zero() -> None:
    mask = np.ones((50, 50), dtype=np.uint8) * 255
    assert _overlap(mask, (60, 60, 10, 10)) == 0


def test_driver_returns_first_candidate_for_defect() -> None:
    pair = {
        "candidates": [
            {"area": 9000, "similarity": 0.8, "bbox": [0, 0, 10, 10]},
            {"area": 500, "similarity": 0.1, "bbox": [50, 50, 10, 10]},
        ]
    }
    drive, missing = _driver(pair)
    assert missing is None
    assert drive["area"] == 9000


def test_driver_reports_missing_when_candidates_absent() -> None:
    assert _driver({})[1] == "candidates-field-missing"
    assert _driver({"candidates": []})[1] == "no-candidates-cached"


def test_veto_label_flips_when_similarity_at_or_above_cutoff() -> None:
    assert _veto_label(0.80, 0.80) == "flip"
    assert _veto_label(0.81, 0.80) == "flip"
    assert _veto_label(0.79, 0.80) == "keep"


def test_veto_label_is_na_for_missing_similarity() -> None:
    assert _veto_label(None, 0.80) == "n/a"
