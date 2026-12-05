"""Adapter exposing the baseline detector under the shared ``roi.contracts.Detector`` API.

The heavy lifting lives in the top-level :mod:`detect` module, which still owns the
CLI and the knob-level ``detect_change`` function. This module only re-shapes its
output into :class:`roi.contracts.DetectionResult` so the integration pipeline can
import ``roi.detect.detect`` directly.

Detector-side uncertainty (e.g. a near-empty ``valid_mask``) is intentionally
collapsed to ``has_change=False`` with ``score=0.0`` because, per the shared
contract, uncertainty is expressed by the alignment stage via ``AlignStatus``.
"""

from __future__ import annotations

import numpy as np

import detect as _baseline
from roi.contracts import DetectionResult, clip_to_valid, validate_mask


def detect(
    aligned_reference: np.ndarray,
    query: np.ndarray,
    valid_mask: np.ndarray,
    **kwargs: object,
) -> DetectionResult:
    """Run the baseline detector and return a contract-compliant result.

    ``kwargs`` are forwarded to :func:`detect.detect_change` so callers can still
    tune ``diff_floor``, ``min_component_area`` and friends.
    """
    shape = query.shape[:2]
    validate_mask(valid_mask, shape, "valid_mask")

    raw = _baseline.detect_change(aligned_reference, query, valid_mask, **kwargs)
    change_mask = clip_to_valid(raw.change_mask.astype(np.uint8), valid_mask)

    has_change = raw.decision == _baseline.DECISION_DEFECT
    valid_area = max(raw.valid_area_px, 1)
    score = float(np.clip(raw.changed_area_px / valid_area, 0.0, 1.0))
    if raw.decision == _baseline.DECISION_UNCERTAIN:
        change_mask = np.zeros(shape, dtype=np.uint8)
        score = 0.0

    validate_mask(change_mask, shape, "change_mask")
    return DetectionResult(change_mask=change_mask, has_change=has_change, score=score)
