"""Smoke tests for roi.verify geometry helpers and the no-backend path.

These tests do not require the optional ``verify`` extras; they exercise the
contract that the verifier emits a complete per-candidate record even without
a loaded feature extractor, and that ``is_available`` reports honestly.
"""

from __future__ import annotations

import cv2
import numpy as np

from roi.detect import Candidate, detect_change
from roi.verify import (
    coverage_in,
    is_available,
    pad_bbox,
    verify_candidates,
)

H, W = 240, 320


def _valid() -> np.ndarray:
    m = np.zeros((H, W), dtype=np.uint8)
    m[20:-20, 20:-20] = 255
    return m


def test_pad_bbox_clips_to_image() -> None:
    assert pad_bbox((0, 0, 10, 10), 5, (H, W)) == (0, 0, 15, 15)
    assert pad_bbox((315, 235, 5, 5), 10, (H, W)) == (305, 225, 15, 15)


def test_coverage_in_reports_valid_fraction() -> None:
    v = _valid()
    assert coverage_in(v, (0, 0, 20, 20)) == 0.0
    assert coverage_in(v, (100, 100, 20, 20)) == 1.0


def test_verify_candidates_without_backend_emits_full_records() -> None:
    cands = (
        Candidate(bbox=(40, 40, 20, 20), area=400, coverage=0.001, peak=200),
        Candidate(bbox=(0, 0, 10, 10), area=100, coverage=0.0003, peak=180),
    )
    img = np.zeros((H, W, 3), dtype=np.uint8)
    records = verify_candidates(img, img, _valid(), cands, backend=None)
    assert len(records) == 2
    assert all(r.status == "unverified" for r in records)
    assert records[0].reason == "backend-unavailable"
    assert all(r.similarity is None for r in records)
    assert records[0].area == 400
    assert records[1].area == 100


def test_verify_candidates_flags_low_coverage() -> None:
    class FakeBackend:
        name = "fake"

        def encode(self, crops):
            return np.zeros((len(crops), 4), dtype=np.float32)

    cands = (Candidate(bbox=(0, 0, 10, 10), area=100, coverage=0.0003, peak=180),)
    img = np.zeros((H, W, 3), dtype=np.uint8)
    records = verify_candidates(
        img, img, _valid(), cands, backend=FakeBackend(), pad=2, min_coverage=0.5
    )
    assert records[0].status == "unverified"
    assert records[0].reason.startswith("low-coverage")


def test_detector_exposes_candidate_components_with_bboxes() -> None:
    rng = np.random.default_rng(0)
    img = rng.integers(60, 180, size=(H, W, 3), dtype=np.uint8)
    cv2.rectangle(img, (40, 40), (120, 160), (200, 180, 90), thickness=-1)
    cv2.circle(img, (220, 120), 35, (90, 180, 210), thickness=-1)
    qry = img.copy()
    cv2.rectangle(qry, (160, 60), (200, 110), (255, 255, 255), thickness=-1)

    result = detect_change(img, qry, _valid())
    assert result.candidates, "detector must surface at least one candidate"
    top = result.candidates[0]
    assert top.area >= 500
    x, y, w, h = top.bbox
    assert 0 <= x and 0 <= y and x + w <= W and y + h <= H
    assert top.coverage > 0.0


def test_is_available_is_a_bool() -> None:
    # Whether extras are installed in this environment is not asserted;
    # only that the probe does not raise and returns a bool.
    assert isinstance(is_available(), bool)
