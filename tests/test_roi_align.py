"""Verify that roi.align follows the shared Aligner contract on synthetic image pairs."""

import cv2
import numpy as np

from roi.align import align
from roi.contracts import AlignStatus, validate_mask


def _textured_image(height: int = 480, width: int = 640, seed: int = 0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    image = np.full((height, width, 3), 60, np.uint8)
    for _ in range(250):
        x, y = int(rng.integers(0, width - 40)), int(rng.integers(0, height - 40))
        w, h = int(rng.integers(8, 40)), int(rng.integers(8, 40))
        color = tuple(int(c) for c in rng.integers(0, 256, 3))
        cv2.rectangle(image, (x, y), (x + w, y + h), color, -1)
    noise = rng.normal(0, 6, image.shape)
    return np.clip(image + noise, 0, 255).astype(np.uint8)


def _known_homography() -> np.ndarray:
    return np.array([[0.97, 0.03, 12.0], [-0.02, 0.98, 8.0], [1e-5, 2e-5, 1.0]])


def test_align_recovers_known_homography_and_returns_contract_masks() -> None:
    reference = _textured_image()
    height, width = reference.shape[:2]
    query = cv2.warpPerspective(reference, _known_homography(), (width, height))

    result = align(reference, query)

    assert result.status is AlignStatus.OK, result.reason
    assert result.aligned_reference.shape == query.shape
    validate_mask(result.valid_mask, query.shape[:2], "valid_mask")
    inside = result.valid_mask == 255
    assert inside.mean() > 0.8
    diff = cv2.absdiff(result.aligned_reference, query).max(axis=2)
    assert np.median(diff[inside]) < 10


def test_align_excludes_flat_gray_occluder_from_valid_mask() -> None:
    reference = _textured_image(seed=1)
    query = reference.copy()
    query[100:260, 300:500] = 128

    result = align(reference, query)

    validate_mask(result.valid_mask, query.shape[:2], "valid_mask")
    assert (result.valid_mask[110:250, 310:490] == 0).all()
    assert result.valid_mask[20:80, 20:200].mean() > 250


def test_align_fails_cleanly_on_unrelated_images() -> None:
    reference = np.full((240, 320, 3), 90, np.uint8)
    query = _textured_image(240, 320, seed=2)

    result = align(reference, query)

    assert result.status is AlignStatus.FAILED
    validate_mask(result.valid_mask, query.shape[:2], "valid_mask")
