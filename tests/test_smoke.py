"""Run the documented entry point end to end on a tiny generated dataset."""

import json
import subprocess
import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]


def run_main(*args: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, "main.py", *args],
        cwd=ROOT,
        capture_output=True,
        text=True,
        timeout=60,
        check=False,
    )


def make_dataset(tmp_path: Path) -> Path:
    rng = np.random.default_rng(0)
    image = rng.integers(60, 180, size=(48, 64, 3), dtype=np.uint8)
    pair_dir = tmp_path / "pairs" / "roi_p_001"
    pair_dir.mkdir(parents=True)
    cv2.imwrite(str(pair_dir / "reference.png"), image)
    cv2.imwrite(str(pair_dir / "query.png"), image)
    inputs = tmp_path / "inputs.json"
    entry = {
        "id": "roi_p_001",
        "reference": "pairs/roi_p_001/reference.png",
        "query": "pairs/roi_p_001/query.png",
    }
    inputs.write_text(json.dumps([entry]), encoding="utf-8")
    return inputs


def test_entry_point_runs_pipeline_and_writes_results(tmp_path: Path) -> None:
    inputs = make_dataset(tmp_path)
    out_dir = tmp_path / "out"

    result = run_main("--inputs", str(inputs), "--out", str(out_dir), "--detector", "real")

    assert result.returncode == 0, result.stderr
    records = json.loads((out_dir / "results.json").read_text(encoding="utf-8"))
    assert [record["id"] for record in records] == ["roi_p_001"]
    assert (out_dir / "roi_p_001" / "change_mask.png").is_file()
    assert (out_dir / "roi_p_001" / "overlay.jpg").is_file()
    assert (out_dir / "index.html").is_file()
    assert "roi_p_001" in result.stdout


def test_entry_point_rejects_unknown_pair_ids(tmp_path: Path) -> None:
    inputs = make_dataset(tmp_path)

    result = run_main("--inputs", str(inputs), "--out", str(tmp_path / "out"), "--ids", "nope")

    assert result.returncode == 2
    assert "nope" in result.stderr
