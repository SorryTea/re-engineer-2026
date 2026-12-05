"""Verify the ground-truth stand-in stages used to build outputs before real modules work."""

import json
from pathlib import Path

import numpy as np
import pytest

from roi.contracts import MASK_OFF, MASK_ON, AlignStatus
from roi.io import PairInput, write_mask
from roi.oracle import load_ground_truth_masks, oracle_aligner_factory, oracle_detector_factory

SHAPE = (6, 8)


@pytest.fixture
def ground_truth(tmp_path: Path) -> Path:
    change = np.full(SHAPE, MASK_OFF, dtype=np.uint8)
    change[1:3, 2:4] = MASK_ON
    valid = np.full(SHAPE, MASK_ON, dtype=np.uint8)
    valid[:, 0] = MASK_OFF
    write_mask(tmp_path / "ground_truth/roi_p_001/change_mask.png", change)
    write_mask(tmp_path / "ground_truth/roi_p_001/valid_mask.png", valid)
    path = tmp_path / "ground_truth.json"
    entry = {
        "id": "roi_p_001",
        "change_mask": "ground_truth/roi_p_001/change_mask.png",
        "valid_mask": "ground_truth/roi_p_001/valid_mask.png",
        "has_change": True,
    }
    path.write_text(json.dumps([entry]), encoding="utf-8")
    return path


def pair(pair_id: str = "roi_p_001") -> PairInput:
    return PairInput(pair_id, Path("unused-ref.jpg"), Path("unused-query.jpg"))


def test_oracle_aligner_returns_ground_truth_valid_mask(ground_truth: Path) -> None:
    masks = load_ground_truth_masks(ground_truth)
    image = np.zeros((*SHAPE, 3), dtype=np.uint8)

    result = oracle_aligner_factory(masks)(pair())(image, image)

    assert result.status is AlignStatus.OK
    assert (result.valid_mask[:, 0] == MASK_OFF).all()
    assert (result.valid_mask[:, 1:] == MASK_ON).all()


def test_oracle_detector_returns_ground_truth_change_mask(ground_truth: Path) -> None:
    masks = load_ground_truth_masks(ground_truth)
    image = np.zeros((*SHAPE, 3), dtype=np.uint8)
    valid = np.full(SHAPE, MASK_ON, dtype=np.uint8)

    result = oracle_detector_factory(masks)(pair())(image, image, valid)

    assert result.has_change is True
    assert result.score == 1.0
    assert int((result.change_mask == MASK_ON).sum()) == 4


def test_oracle_raises_clear_error_for_unknown_pair(ground_truth: Path) -> None:
    masks = load_ground_truth_masks(ground_truth)

    with pytest.raises(KeyError, match="roi_p_999"):
        oracle_detector_factory(masks)(pair("roi_p_999"))
