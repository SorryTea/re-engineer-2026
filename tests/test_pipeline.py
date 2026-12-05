"""Verify batch processing, failure handling and status merging in the pipeline."""

from pathlib import Path

import cv2
import numpy as np

from roi.contracts import MASK_OFF, MASK_ON, AlignmentResult, AlignStatus, DetectionResult
from roi.io import PairInput, load_results, read_mask
from roi.pipeline import run_pipeline
from roi.stubs import empty_detect, identity_align

SHAPE = (12, 16)


def make_pair(tmp_path: Path, pair_id: str) -> PairInput:
    pair_dir = tmp_path / "pairs" / pair_id
    pair_dir.mkdir(parents=True)
    image = np.full((*SHAPE, 3), 100, dtype=np.uint8)
    cv2.imwrite(str(pair_dir / "reference.png"), image)
    cv2.imwrite(str(pair_dir / "query.png"), image)
    return PairInput(pair_id, pair_dir / "reference.png", pair_dir / "query.png")


def always(stage):
    return lambda _pair: stage


def failing_align(reference: np.ndarray, query: np.ndarray) -> AlignmentResult:
    raise RuntimeError("matcher exploded")


def failed_status_align(reference: np.ndarray, query: np.ndarray) -> AlignmentResult:
    return AlignmentResult(
        aligned_reference=reference,
        valid_mask=np.full(SHAPE, MASK_ON, dtype=np.uint8),
        status=AlignStatus.FAILED,
        reason="only 3 inliers",
    )


def full_change_detect(
    aligned_reference: np.ndarray, query: np.ndarray, valid_mask: np.ndarray
) -> DetectionResult:
    return DetectionResult(
        change_mask=np.full(SHAPE, MASK_ON, dtype=np.uint8), has_change=True, score=1.0
    )


def pixels_but_no_change_detect(
    aligned_reference: np.ndarray, query: np.ndarray, valid_mask: np.ndarray
) -> DetectionResult:
    return DetectionResult(
        change_mask=np.full(SHAPE, MASK_ON, dtype=np.uint8), has_change=False, score=0.4
    )


def half_valid_align(reference: np.ndarray, query: np.ndarray) -> AlignmentResult:
    valid = np.full(SHAPE, MASK_ON, dtype=np.uint8)
    valid[:, : SHAPE[1] // 2] = MASK_OFF
    return AlignmentResult(reference, valid, AlignStatus.OK)


def test_run_pipeline_writes_masks_and_results_for_every_pair(tmp_path: Path) -> None:
    pairs = [make_pair(tmp_path, "roi_p_001"), make_pair(tmp_path, "roi_p_002")]
    out_dir = tmp_path / "out"

    records = run_pipeline(pairs, out_dir, always(identity_align), always(empty_detect))

    assert [record.id for record in records] == ["roi_p_001", "roi_p_002"]
    assert load_results(out_dir / "results.json") == records
    for record in records:
        assert read_mask(out_dir / record.change_mask).shape == SHAPE
        assert record.status is AlignStatus.UNCERTAIN
        assert record.runtime_s >= 0.0


def test_exception_in_one_pair_marks_it_failed_and_continues(tmp_path: Path) -> None:
    pairs = [make_pair(tmp_path, "roi_p_001"), make_pair(tmp_path, "roi_p_002")]
    stages = {"roi_p_001": failing_align, "roi_p_002": identity_align}
    out_dir = tmp_path / "out"

    records = run_pipeline(pairs, out_dir, lambda pair: stages[pair.id], always(empty_detect))

    broken, healthy = records
    assert broken.status is AlignStatus.FAILED
    assert "matcher exploded" in broken.reason
    assert broken.has_change is False
    assert (read_mask(out_dir / broken.change_mask) == MASK_OFF).all()
    assert (read_mask(out_dir / broken.valid_mask) == MASK_OFF).all()
    assert healthy.status is AlignStatus.UNCERTAIN


def test_failed_alignment_skips_detection_and_writes_empty_masks(tmp_path: Path) -> None:
    pairs = [make_pair(tmp_path, "roi_p_001")]
    out_dir = tmp_path / "out"

    (record,) = run_pipeline(
        pairs, out_dir, always(failed_status_align), always(full_change_detect)
    )

    assert record.status is AlignStatus.FAILED
    assert record.has_change is False
    assert record.reason == "only 3 inliers"
    assert (read_mask(out_dir / record.change_mask) == MASK_OFF).all()


def test_change_outside_valid_area_is_clipped_before_saving(tmp_path: Path) -> None:
    pairs = [make_pair(tmp_path, "roi_p_001")]
    out_dir = tmp_path / "out"

    (record,) = run_pipeline(pairs, out_dir, always(half_valid_align), always(full_change_detect))

    change = read_mask(out_dir / record.change_mask)
    assert (change[:, : SHAPE[1] // 2] == MASK_OFF).all()
    assert (change[:, SHAPE[1] // 2 :] == MASK_ON).all()
    assert record.has_change is True


def test_no_change_decision_saves_an_empty_change_mask(tmp_path: Path) -> None:
    pairs = [make_pair(tmp_path, "roi_p_001")]
    out_dir = tmp_path / "out"

    (record,) = run_pipeline(
        pairs, out_dir, always(identity_align), always(pixels_but_no_change_detect)
    )

    assert record.has_change is False
    assert record.score == 0.0
    assert (read_mask(out_dir / record.change_mask) == MASK_OFF).all()


def test_unreadable_query_is_reported_without_masks(tmp_path: Path) -> None:
    pair = make_pair(tmp_path, "roi_p_001")
    pair.query.unlink()
    out_dir = tmp_path / "out"

    (record,) = run_pipeline([pair], out_dir, always(identity_align), always(empty_detect))

    assert record.status is AlignStatus.FAILED
    assert record.change_mask == ""
    assert "not found" in record.reason
