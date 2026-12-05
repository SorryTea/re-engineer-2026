"""Placeholder stages with the real signatures, so the pipeline runs end to end today.

Swap them for ``roi.align.align`` and ``roi.detect.detect`` once those modules land.
"""

import cv2
import numpy as np

from roi.contracts import MASK_OFF, MASK_ON, AlignmentResult, AlignStatus, DetectionResult


def identity_align(reference: np.ndarray, query: np.ndarray) -> AlignmentResult:
    """Pretend the images are already aligned; resize the reference to the query size."""
    height, width = query.shape[:2]
    aligned = reference
    if reference.shape[:2] != (height, width):
        aligned = cv2.resize(reference, (width, height), interpolation=cv2.INTER_AREA)
    return AlignmentResult(
        aligned_reference=aligned,
        valid_mask=np.full((height, width), MASK_ON, dtype=np.uint8),
        status=AlignStatus.UNCERTAIN,
        reason="identity stub: no alignment performed",
    )


def empty_detect(
    aligned_reference: np.ndarray, query: np.ndarray, valid_mask: np.ndarray
) -> DetectionResult:
    """Report no change anywhere; this is also the all-zero evaluation baseline."""
    return DetectionResult(
        change_mask=np.full(valid_mask.shape, MASK_OFF, dtype=np.uint8),
        has_change=False,
        score=0.0,
    )
