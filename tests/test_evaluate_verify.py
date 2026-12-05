"""Unit tests for evaluate_verify.

Cover the veto semantics (preserve non-defect baseline, veto the driving
candidate of a defect baseline, handle missing fields literally) and the
bbox-overlap helper.
"""

from __future__ import annotations

import io
from contextlib import redirect_stdout

import numpy as np

from evaluate_verify import (
    _driver,
    _overlap,
    _veto_label,
    _veto_summary,
    _veto_table,
    is_veto_eligible,
)


def test_overlap_none_mask_is_zero() -> None:
    assert _overlap(None, (0, 0, 10, 10)) == 0


def test_overlap_counts_pixels_inside_bbox() -> None:
    mask = np.zeros((100, 200), dtype=np.uint8)
    mask[20:40, 30:60] = 255  # 20x30 = 600 defect pixels
    assert _overlap(mask, (0, 0, 10, 10)) == 0
    assert _overlap(mask, (30, 20, 30, 20)) == 600
    assert _overlap(mask, (40, 25, 10, 10)) == 100


def test_overlap_empty_slice_is_zero() -> None:
    mask = np.ones((50, 50), dtype=np.uint8) * 255
    assert _overlap(mask, (60, 60, 10, 10)) == 0


def test_driver_returns_first_candidate_for_defect() -> None:
    pair = {
        "candidates": [
            {"area": 9000, "similarity": 0.8, "bbox": [0, 0, 10, 10]},
            {"area": 500, "similarity": 0.1, "bbox": [50, 50, 10, 10]},
        ]
    }
    drive, missing = _driver(pair)
    assert missing is None
    assert drive["area"] == 9000


def test_driver_reports_missing_when_candidates_absent() -> None:
    assert _driver({})[1] == "candidates-field-missing"
    assert _driver({"candidates": []})[1] == "no-candidates-cached"


def test_veto_label_flips_when_similarity_at_or_above_cutoff() -> None:
    assert _veto_label(0.80, 0.80) == "flip"
    assert _veto_label(0.81, 0.80) == "flip"
    assert _veto_label(0.79, 0.80) == "keep"


def test_veto_label_is_na_for_missing_similarity() -> None:
    assert _veto_label(None, 0.80) == "n/a"


def _uncertain_defect_pair_with_vetoable_sim() -> dict:
    """Pair with uncertain alignment, defect decision, and a driving-candidate
    similarity high enough that a 0.70 veto would otherwise flip it."""
    return {
        "id": "roi_p_007",
        "align_status": "uncertain",
        "decision": "defect",
        "candidates": [
            {
                "area": 13366,
                "coverage": 1.0,
                "peak": 180,
                "similarity": 0.755,
                "bbox": [0, 0, 10, 10],
            }
        ],
    }


def test_uncertain_alignment_is_not_veto_eligible() -> None:
    pair = _uncertain_defect_pair_with_vetoable_sim()
    assert is_veto_eligible(pair) is False


def test_veto_table_uncertain_pair_shows_na_in_every_veto_column(tmp_path) -> None:
    pair = _uncertain_defect_pair_with_vetoable_sim()
    buf = io.StringIO()
    with redirect_stdout(buf):
        _veto_table([pair], tmp_path, {}, [0.70, 0.80, 0.90])
    lines = [line for line in buf.getvalue().splitlines() if line.startswith("roi_p_007")]
    assert len(lines) == 1, buf.getvalue()
    row = lines[0]
    assert "uncertain" in row
    assert "defect" in row
    assert row.count("n/a") == 3
    assert "flip" not in row
    assert "keep" not in row


def test_veto_summary_counts_uncertain_pair_separately(tmp_path) -> None:
    pair = _uncertain_defect_pair_with_vetoable_sim()
    buf = io.StringIO()
    with redirect_stdout(buf):
        _veto_summary([pair], tmp_path, {}, [0.70])
    out = buf.getvalue()
    # baseline row counts one uncertain pair, zero FP/TN/TP/FN
    baseline_line = next(line for line in out.splitlines() if line.lstrip().startswith("baseline"))
    assert baseline_line.split() == ["baseline", "0", "0", "0", "0", "1", "-"]
    # cutoff 0.70 row must agree: still exactly one uncertain pair, nothing vetoed
    cutoff_line = next(line for line in out.splitlines() if line.lstrip().startswith("0.70"))
    fields = cutoff_line.split()
    assert fields[0] == "0.70"
    assert fields[1:] == ["0", "0", "0", "0", "1", "-"]
