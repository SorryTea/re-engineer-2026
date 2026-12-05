"""Physical change detection between an aligned reference and a query image.

The detector consumes a reference already aligned to the query frame, the query
image itself and a binary comparability mask (``valid_mask``, 255 = comparable,
0 = excluded). It returns a binary change mask in query coordinates and a
per-pair decision in {``defect``, ``no_defect``, ``uncertain``}.

The pipeline is a classic CPU-only baseline:

1. convert both images to grayscale,
2. compensate a global gain/offset over the comparable region,
3. compute the absolute difference, lightly blurred to kill sensor noise,
4. threshold using an Otsu value restricted to the valid region (with a
   configurable floor so flat pairs do not amplify noise),
5. clean the mask morphologically and keep connected components above a
   minimum area,
6. report ``uncertain`` when the comparable area is too small to decide.

All thresholds are exposed as keyword arguments and mirrored by the CLI.
"""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import asdict, dataclass
from pathlib import Path

import cv2
import numpy as np

Decision = str  # "defect" | "no_defect" | "uncertain"

DECISION_DEFECT: Decision = "defect"
DECISION_NO_DEFECT: Decision = "no_defect"
DECISION_UNCERTAIN: Decision = "uncertain"


@dataclass(frozen=True)
class Candidate:
    """One retained connected component surfaced to downstream verifiers.

    ``bbox`` is ``(x, y, w, h)`` in query coordinates. ``area`` is the component
    area in pixels. ``coverage`` is ``area / scoring_area`` (the eroded valid
    region used for thresholding), suitable as a coarse "comparable support"
    score.
    """

    bbox: tuple[int, int, int, int]
    area: int
    coverage: float
    peak: int


@dataclass
class DetectionResult:
    decision: Decision
    change_mask: np.ndarray  # uint8 HxW, values in {0, 255}
    changed_area_px: int
    valid_area_px: int
    reason: str
    candidates: tuple[Candidate, ...] = ()

    def to_json(self) -> dict:
        d = asdict(self)
        d.pop("change_mask")
        return d


def _to_gray(image: np.ndarray) -> np.ndarray:
    if image.ndim == 2:
        return image
    if image.ndim == 3 and image.shape[2] == 3:
        return cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    if image.ndim == 3 and image.shape[2] == 4:
        return cv2.cvtColor(image, cv2.COLOR_BGRA2GRAY)
    raise ValueError(f"Unsupported image shape: {image.shape}")


def _normalize_mask(mask: np.ndarray, shape: tuple[int, int]) -> np.ndarray:
    if mask.shape[:2] != shape:
        raise ValueError(f"valid_mask shape {mask.shape[:2]} does not match query shape {shape}")
    if mask.ndim == 3:
        mask = mask[..., 0]
    return (mask > 127).astype(np.uint8) * 255


def _gain_offset_compensate(
    ref_gray: np.ndarray, qry_gray: np.ndarray, valid: np.ndarray
) -> np.ndarray:
    """Match reference brightness to the query over the valid region (y = a*x + b)."""
    sel = valid > 0
    if sel.sum() < 100:
        return ref_gray.astype(np.float32)
    x = ref_gray[sel].astype(np.float32)
    y = qry_gray[sel].astype(np.float32)
    x_mean = x.mean()
    y_mean = y.mean()
    x_var = float(((x - x_mean) ** 2).mean())
    if x_var < 1e-3:
        a = 1.0
        b = y_mean - x_mean
    else:
        a = float(((x - x_mean) * (y - y_mean)).mean() / x_var)
        a = float(np.clip(a, 0.5, 2.0))
        b = y_mean - a * x_mean
    return np.clip(a * ref_gray.astype(np.float32) + b, 0.0, 255.0)


def _otsu_in_region(values: np.ndarray) -> float:
    if values.size == 0:
        return 255.0
    v = values.astype(np.uint8)
    thr, _ = cv2.threshold(v, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    return float(thr)


def detect_change(
    reference: np.ndarray,
    query: np.ndarray,
    valid_mask: np.ndarray,
    *,
    blur_sigma: float = 1.2,
    diff_floor: int = 18,
    min_valid_fraction: float = 0.02,
    min_component_area: int = 500,
    morph_kernel: int = 5,
    boundary_erode_px: int = 14,
    mad_k: float = 3.0,
    use_gradient_gate: bool = True,
    grad_component_min: float = 12.0,
    decision_area_ratio: float = 0.0,
    top_component_ratio: float = 0.002,
    top_peak_residual: int = 140,
) -> DetectionResult:
    """Detect physical changes between an aligned reference and a query.

    Parameters
    ----------
    reference : HxW or HxWx3 uint8, already aligned to the query frame.
    query : HxW or HxWx3 uint8 in its original coordinate system.
    valid_mask : HxW uint8, 255 where the two images are comparable, 0 elsewhere.
    blur_sigma : Gaussian sigma applied to the difference image.
    diff_floor : Minimum intensity threshold (0-255) below which Otsu is ignored.
        Prevents flat/no-change pairs from being thresholded on noise.
    min_valid_fraction : Smallest valid area (as fraction of the frame) that is
        considered sufficient to make a decision. Below this the result is
        ``uncertain``.
    min_component_area : Connected components smaller than this (in pixels) are
        dropped from the final mask.
    morph_kernel : Square kernel size used for open+close cleanup.
    boundary_erode_px : Pixels to erode from ``valid_mask`` before thresholding, so
        residuals from imperfect alignment near the warped-reference boundary do
        not count as change. The returned ``valid_mask`` is untouched by this.
    mad_k : Robust threshold multiplier applied to ``median + mad_k * MAD`` of the
        intensity residual inside the eroded region. Prevents high-noise pairs
        (strong illumination/exposure drift) from flooding Otsu.
    use_gradient_gate : If True, each surviving connected component must have a
        median gradient-magnitude residual above ``grad_component_min`` to be
        kept. Smooth illumination drifts have near-zero gradient residual and
        are filtered out; missing/moved physical parts stay.
    grad_component_min : Per-component gradient-residual floor.
    decision_area_ratio : Minimum (changed_area / scoring_area) to declare a
        defect at the pair level.
    top_component_ratio : Minimum (largest_component_area / scoring_area) to
        declare a defect. Distinguishes a compact structural change from a halo
        of small residuals.
    top_peak_residual : Minimum peak intensity residual (0-255) inside the
        largest kept component to declare a defect. High-contrast changes
        (missing dark parts on a bright substrate or vice-versa) produce
        residual peaks well above the threshold; smooth illumination residuals
        stay close to it. Set to 0 to disable.
    """
    if reference.shape[:2] != query.shape[:2]:
        raise ValueError(
            f"reference {reference.shape[:2]} must match query {query.shape[:2]}; "
            "alignment should resample the reference into query coordinates first"
        )

    h, w = query.shape[:2]
    valid = _normalize_mask(valid_mask, (h, w))
    empty_mask = np.zeros((h, w), dtype=np.uint8)

    valid_area = int((valid > 0).sum())
    frame_area = h * w
    if valid_area < max(1, int(min_valid_fraction * frame_area)):
        return DetectionResult(
            decision=DECISION_UNCERTAIN,
            change_mask=empty_mask,
            changed_area_px=0,
            valid_area_px=valid_area,
            reason=(
                f"valid region covers {valid_area}/{frame_area} px "
                f"(< {min_valid_fraction:.1%}); cannot decide"
            ),
        )

    ref_gray = _to_gray(reference)
    qry_gray = _to_gray(query)

    ref_adj = _gain_offset_compensate(ref_gray, qry_gray, valid)

    diff = np.abs(qry_gray.astype(np.float32) - ref_adj)
    if blur_sigma > 0:
        diff = cv2.GaussianBlur(diff, (0, 0), sigmaX=blur_sigma, sigmaY=blur_sigma)
    diff_u8 = np.clip(diff, 0, 255).astype(np.uint8)

    scoring = valid.copy()
    if boundary_erode_px > 0:
        k_er = 2 * boundary_erode_px + 1
        scoring = cv2.erode(scoring, cv2.getStructuringElement(cv2.MORPH_RECT, (k_er, k_er)))

    region_values = diff_u8[scoring > 0]
    if region_values.size < 100:
        return DetectionResult(
            decision=DECISION_UNCERTAIN,
            change_mask=empty_mask,
            changed_area_px=0,
            valid_area_px=valid_area,
            reason="scoring region too small after boundary erosion",
        )
    otsu_thr = _otsu_in_region(region_values)
    med = float(np.median(region_values))
    mad = float(np.median(np.abs(region_values.astype(np.float32) - med))) + 1e-3
    mad_thr = med + mad_k * mad
    threshold = max(float(diff_floor), otsu_thr, mad_thr)

    raw = (diff_u8 >= threshold).astype(np.uint8) * 255
    raw[scoring == 0] = 0

    if use_gradient_gate:
        gx_r = cv2.Sobel(ref_adj, cv2.CV_32F, 1, 0, ksize=3)
        gy_r = cv2.Sobel(ref_adj, cv2.CV_32F, 0, 1, ksize=3)
        gm_r = np.hypot(gx_r, gy_r)
        gx_q = cv2.Sobel(qry_gray.astype(np.float32), cv2.CV_32F, 1, 0, ksize=3)
        gy_q = cv2.Sobel(qry_gray.astype(np.float32), cv2.CV_32F, 0, 1, ksize=3)
        gm_q = np.hypot(gx_q, gy_q)
        gdiff = np.abs(gm_q - gm_r)
    else:
        gdiff = None

    if morph_kernel >= 3:
        k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (morph_kernel, morph_kernel))
        raw = cv2.morphologyEx(raw, cv2.MORPH_OPEN, k)
        raw = cv2.morphologyEx(raw, cv2.MORPH_CLOSE, k)
        raw[scoring == 0] = 0

    num, labels, stats, _ = cv2.connectedComponentsWithStats(raw, connectivity=8)
    cleaned = np.zeros_like(raw)
    kept_area = 0
    top_area = 0
    top_peak = 0
    scoring_area = int((scoring > 0).sum())
    ratio_den = max(scoring_area, 1)
    candidates: list[Candidate] = []
    for i in range(1, num):
        area = int(stats[i, cv2.CC_STAT_AREA])
        if area < min_component_area:
            continue
        comp = labels == i
        if gdiff is not None and float(np.median(gdiff[comp])) < grad_component_min:
            continue
        cleaned[comp] = 255
        kept_area += area
        peak = int(diff_u8[comp].max())
        candidates.append(
            Candidate(
                bbox=(
                    int(stats[i, cv2.CC_STAT_LEFT]),
                    int(stats[i, cv2.CC_STAT_TOP]),
                    int(stats[i, cv2.CC_STAT_WIDTH]),
                    int(stats[i, cv2.CC_STAT_HEIGHT]),
                ),
                area=area,
                coverage=area / ratio_den,
                peak=peak,
            )
        )
        if area > top_area:
            top_area = area
            top_peak = peak
    candidates.sort(key=lambda c: -c.area)
    area_ratio = kept_area / ratio_den
    top_ratio = top_area / ratio_den
    if (
        area_ratio >= decision_area_ratio
        and top_ratio >= top_component_ratio
        and top_peak >= top_peak_residual
    ):
        decision = DECISION_DEFECT
        reason = (
            f"{kept_area} px kept, top_comp={top_area} peak={top_peak} "
            f"(area_ratio={area_ratio:.4f}, top_ratio={top_ratio:.4f}, "
            f"threshold={threshold:.1f})"
        )
    else:
        decision = DECISION_NO_DEFECT
        reason = (
            f"{kept_area} px kept, top_comp={top_area} peak={top_peak} "
            f"(area_ratio={area_ratio:.4f}, top_ratio={top_ratio:.4f}, "
            f"peak_floor={top_peak_residual}, threshold={threshold:.1f})"
        )

    return DetectionResult(
        decision=decision,
        change_mask=cleaned,
        changed_area_px=kept_area,
        valid_area_px=valid_area,
        reason=reason,
        candidates=tuple(candidates),
    )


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
    parser.add_argument("--min-component-area", type=int, default=200)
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
