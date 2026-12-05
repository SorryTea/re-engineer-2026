"""Verify the placeholder stages that let the pipeline run before real modules land."""

import numpy as np

from roi.contracts import MASK_OFF, MASK_ON, AlignStatus, validate_mask, validate_mask_pair
from roi.stubs import empty_detect, identity_align


def test_identity_align_returns_reference_in_query_frame_with_full_valid_mask() -> None:
    reference = np.full((20, 30, 3), 7, dtype=np.uint8)
    query = np.zeros((10, 15, 3), dtype=np.uint8)

    result = identity_align(reference, query)

    assert result.aligned_reference.shape == query.shape
    validate_mask(result.valid_mask, query.shape[:2], "valid_mask")
    assert (result.valid_mask == MASK_ON).all()
    assert result.status is AlignStatus.UNCERTAIN
    assert "stub" in result.reason


def test_empty_detect_reports_no_change() -> None:
    query = np.zeros((10, 15, 3), dtype=np.uint8)
    valid = np.full((10, 15), MASK_ON, dtype=np.uint8)

    result = empty_detect(query, query, valid)

    validate_mask_pair(result.change_mask, valid, query.shape[:2])
    assert (result.change_mask == MASK_OFF).all()
    assert result.has_change is False
    assert result.score == 0.0
