"""CLI for the alignment stage: ``uv run align.py``.

Processes every pair in ``REalityOrIlusion/inputs.json``, writes
``out/<id>/aligned_ref.png``, ``valid_mask.png`` and ``status.json``, and prints the IoU
of our ``valid_mask`` against the ground-truth one when ``ground_truth.json`` is present.
The algorithm itself lives in :mod:`roi.align`.
"""

import json
from pathlib import Path

import cv2
import numpy as np

from roi.align import align_with_details
from roi.io import DATA_DIR, load_pairs, read_image, read_mask

DATA = DATA_DIR  # team-standard dataset location, see roi/io.py
OUT = Path("out")


def _iou(a: np.ndarray, b: np.ndarray) -> float:
    a, b = a > 127, b > 127
    union = np.logical_or(a, b).sum()
    return float(np.logical_and(a, b).sum() / union) if union else 1.0


def main() -> None:
    pairs = load_pairs(DATA / "inputs.json")
    gt_path = DATA / "ground_truth.json"
    gt = {}
    if gt_path.exists():
        gt = {g["id"]: g for g in json.loads(gt_path.read_text(encoding="utf-8"))}
    ious = []
    for pair in pairs:
        pid = pair.id
        result, status = align_with_details(read_image(pair.reference), read_image(pair.query))
        aligned, valid = result.aligned_reference, result.valid_mask
        out_dir = OUT / pid
        out_dir.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(out_dir / "aligned_ref.png"), aligned)
        cv2.imwrite(str(out_dir / "valid_mask.png"), valid)
        (out_dir / "status.json").write_text(json.dumps(status, indent=2), encoding="utf-8")
        line = f"{pid}  {status['status']:9s} inl={status.get('inliers', 0):5d}"
        line += f" reproj={status.get('reproj_median_px', float('nan')):.2f}"
        line += f" ncc={status.get('grad_ncc', float('nan')):.3f} {status.get('method', '-'):12s}"
        if pid in gt:
            g = read_mask(DATA / gt[pid]["valid_mask"])
            iou = _iou(valid, g)
            ious.append(iou)
            line += f"  IoU(valid)={iou:.4f}"
        print(line, status.get("reason", ""))
    if ious:
        print(f"mean IoU(valid) = {np.mean(ious):.4f}  min = {np.min(ious):.4f}")


if __name__ == "__main__":
    main()
