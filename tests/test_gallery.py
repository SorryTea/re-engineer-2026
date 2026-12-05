"""Verify the static HTML gallery lists every pair safely and links its outputs."""

from pathlib import Path

from roi.contracts import AlignStatus
from roi.gallery import GALLERY_FILENAME, write_gallery
from roi.io import PairRecord
from roi.visualize import OVERLAY_FILENAME


def make_record(pair_id: str, **overrides: object) -> PairRecord:
    fields = {
        "id": pair_id,
        "has_change": False,
        "status": AlignStatus.OK,
        "score": 0.0,
        "change_mask": f"{pair_id}/change_mask.png",
        "valid_mask": f"{pair_id}/valid_mask.png",
    }
    return PairRecord(**{**fields, **overrides})


def test_gallery_lists_every_pair_with_decision_and_status(tmp_path: Path) -> None:
    (tmp_path / "roi_p_001").mkdir()
    (tmp_path / "roi_p_001" / OVERLAY_FILENAME).write_bytes(b"jpg")
    records = [
        make_record("roi_p_001", has_change=True, score=0.25),
        make_record("roi_p_002", status=AlignStatus.UNCERTAIN, reason="few inliers"),
    ]

    path = write_gallery(tmp_path, records)
    html = path.read_text(encoding="utf-8")

    assert path == tmp_path / GALLERY_FILENAME
    assert "roi_p_001" in html and "roi_p_002" in html
    assert f'src="roi_p_001/{OVERLAY_FILENAME}"' in html
    assert "Change detected" in html and "No change" in html
    assert "uncertain" in html and "few inliers" in html
    assert "2 pairs" in html


def test_gallery_escapes_reason_text(tmp_path: Path) -> None:
    records = [make_record("roi_p_001", reason="<script>alert(1)</script>")]

    html = write_gallery(tmp_path, records).read_text(encoding="utf-8")

    assert "<script>alert(1)</script>" not in html
    assert "&lt;script&gt;" in html


def test_gallery_shows_placeholder_when_overlay_is_missing(tmp_path: Path) -> None:
    records = [make_record("roi_p_003", status=AlignStatus.FAILED, change_mask="", valid_mask="")]

    html = write_gallery(tmp_path, records).read_text(encoding="utf-8")

    assert "No overlay" in html
    assert f"roi_p_003/{OVERLAY_FILENAME}" not in html
