"""Verify loading pair lists and writing pipeline outputs in the agreed layout."""

import json
from pathlib import Path

import cv2
import numpy as np
import pytest

from roi.contracts import MASK_OFF, MASK_ON, AlignStatus, MaskFormatError
from roi.io import (
    PairRecord,
    load_pairs,
    load_results,
    read_image,
    read_mask,
    save_pair_masks,
    write_mask,
    write_results,
)

SHAPE = (8, 10)


def write_inputs(tmp_path: Path, entries: list[dict]) -> Path:
    path = tmp_path / "inputs.json"
    path.write_text(json.dumps(entries), encoding="utf-8")
    return path


def test_load_pairs_resolves_paths_relative_to_json_file(tmp_path: Path) -> None:
    inputs = write_inputs(
        tmp_path,
        [{"id": "roi_p_001", "reference": "pairs/a/ref.jpg", "query": "pairs/a/q.jpg"}],
    )

    pairs = load_pairs(inputs)

    assert len(pairs) == 1
    assert pairs[0].id == "roi_p_001"
    assert pairs[0].reference == tmp_path / "pairs/a/ref.jpg"
    assert pairs[0].query == tmp_path / "pairs/a/q.jpg"


@pytest.mark.parametrize(
    ("entries", "message"),
    [
        ({"id": "x"}, "list"),
        ([{"id": "roi_p_001", "reference": "r.jpg"}], "query"),
        ([{"id": "../escape", "reference": "r.jpg", "query": "q.jpg"}], "id"),
        (
            [
                {"id": "roi_p_001", "reference": "r.jpg", "query": "q.jpg"},
                {"id": "roi_p_001", "reference": "r.jpg", "query": "q.jpg"},
            ],
            "duplicate",
        ),
    ],
)
def test_load_pairs_rejects_malformed_inputs(tmp_path: Path, entries: object, message: str) -> None:
    inputs = write_inputs(tmp_path, entries)  # type: ignore[arg-type]

    with pytest.raises(ValueError, match=message):
        load_pairs(inputs)


def test_read_image_returns_bgr_uint8(tmp_path: Path) -> None:
    image = np.zeros((*SHAPE, 3), dtype=np.uint8)
    image[..., 2] = 200  # red channel in BGR order
    path = tmp_path / "image.png"
    cv2.imwrite(str(path), image)

    loaded = read_image(path)

    assert loaded.shape == (*SHAPE, 3)
    assert loaded.dtype == np.uint8
    assert (loaded[..., 2] == 200).all()


def test_read_image_raises_for_missing_file(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        read_image(tmp_path / "missing.jpg")


def test_write_mask_round_trips_through_png(tmp_path: Path) -> None:
    mask = np.zeros(SHAPE, dtype=np.uint8)
    mask[2:4, 3:7] = MASK_ON
    path = tmp_path / "nested" / "mask.png"

    write_mask(path, mask)

    assert np.array_equal(read_mask(path), mask)


def test_write_mask_refuses_lossy_formats(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="PNG"):
        write_mask(tmp_path / "mask.jpg", np.zeros(SHAPE, dtype=np.uint8))


def test_save_pair_masks_writes_agreed_layout(tmp_path: Path) -> None:
    change = np.zeros(SHAPE, dtype=np.uint8)
    change[1, 1] = MASK_ON
    valid = np.full(SHAPE, MASK_ON, dtype=np.uint8)

    change_rel, valid_rel = save_pair_masks(tmp_path, "roi_p_001", change, valid, SHAPE)

    assert change_rel == "roi_p_001/change_mask.png"
    assert valid_rel == "roi_p_001/valid_mask.png"
    assert np.array_equal(read_mask(tmp_path / change_rel), change)
    assert np.array_equal(read_mask(tmp_path / valid_rel), valid)


def test_save_pair_masks_rejects_masks_violating_contract(tmp_path: Path) -> None:
    change = np.full(SHAPE, MASK_ON, dtype=np.uint8)
    valid = np.full(SHAPE, MASK_OFF, dtype=np.uint8)

    with pytest.raises(MaskFormatError):
        save_pair_masks(tmp_path, "roi_p_001", change, valid, SHAPE)

    assert not (tmp_path / "roi_p_001").exists()


def test_results_round_trip_sorted_by_id(tmp_path: Path) -> None:
    records = [
        PairRecord(
            id="roi_p_002",
            has_change=False,
            status=AlignStatus.FAILED,
            score=0.0,
            change_mask="roi_p_002/change_mask.png",
            valid_mask="roi_p_002/valid_mask.png",
            reason="too few matches",
            runtime_s=0.5,
        ),
        PairRecord(
            id="roi_p_001",
            has_change=True,
            status=AlignStatus.OK,
            score=0.9,
            change_mask="roi_p_001/change_mask.png",
            valid_mask="roi_p_001/valid_mask.png",
        ),
    ]

    path = write_results(tmp_path, records)
    loaded = load_results(path)

    assert path == tmp_path / "results.json"
    assert [record.id for record in loaded] == ["roi_p_001", "roi_p_002"]
    assert loaded[1] == records[0]
    raw = json.loads(path.read_text(encoding="utf-8"))
    assert raw[1]["status"] == "failed"
