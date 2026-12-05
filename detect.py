"""CLI for the detection stage: ``uv run detect.py --reference ... --query ... --valid-mask ...``.

Runs the detector on one already-aligned pair, writes the binary change mask and
prints a JSON decision line. The algorithm itself lives in :mod:`roi.detect`.
"""

import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np

from roi.detect import detect_change


def _load_image(path: Path) -> np.ndarray:
    img = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if img is None:
        raise FileNotFoundError(f"cannot read image: {path}")
    return img


def _load_mask(path: Path) -> np.ndarray:
    m = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    if m is None:
        raise FileNotFoundError(f"cannot read mask: {path}")
    return m


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=(
            "Physical change detector. Takes an aligned reference, the query image, "
            "and a comparability mask; writes a binary change mask and prints a JSON "
            "decision line."
        )
    )
    parser.add_argument("--reference", required=True, type=Path, help="aligned reference image")
    parser.add_argument("--query", required=True, type=Path, help="query image")
    parser.add_argument("--valid-mask", required=True, type=Path, help="comparability mask")
    parser.add_argument(
        "--out",
        type=Path,
        default=Path("change_mask.png"),
        help="output path for the binary change mask",
    )
    parser.add_argument("--pair-id", default=None, help="optional pair id echoed in the report")
    parser.add_argument("--diff-floor", type=int, default=18)
    parser.add_argument("--min-valid-fraction", type=float, default=0.02)
    parser.add_argument("--min-component-area", type=int, default=500)
    parser.add_argument("--blur-sigma", type=float, default=1.2)
    parser.add_argument("--morph-kernel", type=int, default=5)
    args = parser.parse_args(argv)

    reference = _load_image(args.reference)
    query = _load_image(args.query)
    valid = _load_mask(args.valid_mask)

    result = detect_change(
        reference,
        query,
        valid,
        blur_sigma=args.blur_sigma,
        diff_floor=args.diff_floor,
        min_valid_fraction=args.min_valid_fraction,
        min_component_area=args.min_component_area,
        morph_kernel=args.morph_kernel,
    )

    args.out.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(args.out), result.change_mask)

    report = {"id": args.pair_id, "mask_path": str(args.out), **result.to_json()}
    print(json.dumps(report, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
