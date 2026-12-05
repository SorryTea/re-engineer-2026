"""Shared data contract between alignment, detection, evaluation and integration.

Conventions every stage relies on:
- Images are BGR ``uint8`` arrays of shape ``(H, W, 3)``, as returned by ``cv2.imread``.
- All masks are in QUERY coordinates: ``(H, W)`` ``uint8`` arrays holding only 0 and 255,
  matching the original size of ``query.jpg``.
- ``change_mask`` must be 0 wherever ``valid_mask`` is 0.
- Alignment warps the reference INTO the query frame, never the other way round.
- ``valid_mask`` excludes both pixels outside the warped reference and occluded regions.
"""

from collections.abc import Callable
from dataclasses import dataclass
from enum import StrEnum

import numpy as np

MASK_ON = 255
MASK_OFF = 0


class MaskFormatError(ValueError):
    """Raised when a mask violates the agreed output format."""


class AlignStatus(StrEnum):
    OK = "ok"
    UNCERTAIN = "uncertain"
    FAILED = "failed"


@dataclass(frozen=True)
class AlignmentResult:
    aligned_reference: np.ndarray
    valid_mask: np.ndarray
    status: AlignStatus
    reason: str = ""


@dataclass(frozen=True)
class DetectionResult:
    change_mask: np.ndarray
    has_change: bool
    score: float


Aligner = Callable[[np.ndarray, np.ndarray], AlignmentResult]
"""``align(reference, query) -> AlignmentResult``"""

Detector = Callable[[np.ndarray, np.ndarray, np.ndarray], DetectionResult]
"""``detect(aligned_reference, query, valid_mask) -> DetectionResult``"""


def validate_mask(mask: np.ndarray, shape: tuple[int, ...], name: str) -> None:
    """Raise ``MaskFormatError`` unless ``mask`` is a binary 0/255 uint8 array of ``shape``."""
    if mask.shape != tuple(shape):
        raise MaskFormatError(f"{name} has shape {mask.shape}, expected {tuple(shape)}")
    if mask.dtype != np.uint8:
        raise MaskFormatError(f"{name} has dtype {mask.dtype}, expected uint8")
    if not np.isin(mask, (MASK_OFF, MASK_ON)).all():
        raise MaskFormatError(f"{name} must contain only 0 and 255")


def validate_mask_pair(
    change_mask: np.ndarray, valid_mask: np.ndarray, shape: tuple[int, ...]
) -> None:
    """Validate both masks and the rule that change never lies outside the valid area."""
    validate_mask(change_mask, shape, "change_mask")
    validate_mask(valid_mask, shape, "valid_mask")
    outside = np.count_nonzero((change_mask == MASK_ON) & (valid_mask == MASK_OFF))
    if outside:
        raise MaskFormatError(f"change_mask has {outside} pixels outside valid_mask")


def clip_to_valid(change_mask: np.ndarray, valid_mask: np.ndarray) -> np.ndarray:
    """Return a copy of ``change_mask`` with every pixel outside ``valid_mask`` set to 0."""
    return np.where(valid_mask == MASK_ON, change_mask, MASK_OFF).astype(np.uint8)
