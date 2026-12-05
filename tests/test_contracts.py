"""Verify the shared mask format that every pipeline stage must respect."""

import numpy as np
import pytest

from roi.contracts import (
    MASK_OFF,
    MASK_ON,
    MaskFormatError,
    clip_to_valid,
    validate_mask,
    validate_mask_pair,
)

SHAPE = (4, 6)


def full_mask(value: int = MASK_ON) -> np.ndarray:
    return np.full(SHAPE, value, dtype=np.uint8)


def test_validate_mask_accepts_binary_uint8_of_expected_shape() -> None:
    mask = full_mask(MASK_OFF)
    mask[1, 2] = MASK_ON

    validate_mask(mask, SHAPE, "change_mask")


@pytest.mark.parametrize(
    ("mask", "message"),
    [
        (np.zeros((4, 5), dtype=np.uint8), "shape"),
        (np.zeros((4, 6, 3), dtype=np.uint8), "shape"),
        (np.zeros(SHAPE, dtype=np.float32), "uint8"),
        (np.full(SHAPE, 128, dtype=np.uint8), "0 and 255"),
    ],
)
def test_validate_mask_rejects_wrong_format(mask: np.ndarray, message: str) -> None:
    with pytest.raises(MaskFormatError, match=message):
        validate_mask(mask, SHAPE, "change_mask")


def test_validate_mask_pair_rejects_change_outside_valid_area() -> None:
    change = full_mask(MASK_OFF)
    change[0, 0] = MASK_ON
    valid = full_mask(MASK_ON)
    valid[0, 0] = MASK_OFF

    with pytest.raises(MaskFormatError, match="outside"):
        validate_mask_pair(change, valid, SHAPE)


def test_clip_to_valid_zeroes_change_outside_valid_without_mutating_input() -> None:
    change = full_mask(MASK_ON)
    valid = full_mask(MASK_ON)
    valid[:, :3] = MASK_OFF

    clipped = clip_to_valid(change, valid)

    assert (clipped[:, :3] == MASK_OFF).all()
    assert (clipped[:, 3:] == MASK_ON).all()
    assert (change == MASK_ON).all()
    validate_mask_pair(clipped, valid, SHAPE)
