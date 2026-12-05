"""Alignment stage: warp the reference image into the query frame.

Implements ``roi.contracts.Aligner``. Pipeline:

1. grayscale + CLAHE on both images, so lighting changes matter less;
2. SIFT keypoints on a downscaled copy, RootSIFT descriptors, ratio test and mutual check;
3. homography reference -> query with MAGSAC (``cv2.USAC_MAGSAC``);
4. optional coarse-to-fine ECC refinement on gradient images, kept only if it lines up better;
5. local colour matching to the query and a capped optical-flow refinement for parallax;
6. ``valid_mask`` = warped reference footprint minus query black borders and flat gray
   occluder rectangles;
7. status from inlier count/ratio, reprojection error and homography sanity checks.
"""

from __future__ import annotations

import cv2
import numpy as np

from roi.contracts import AlignmentResult, AlignStatus

# --- tunables -------------------------------------------------------------------------------
WORK_SIDE = 1024  # longest side of the downscaled copy used for feature matching
RATIO = 0.8  # Lowe ratio test (plus mutual nearest-neighbour check)
RANSAC_THRESH = 4.0  # px, at full query resolution
ECC_SCALES = (0.25, 0.5)  # coarse-to-fine ECC refinement of the homography
MAX_ECC_SHIFT = 40.0  # px; reject an ECC update that moves a corner further than this
ERODE_PX = 1  # shrink the warped footprint so interpolated edges are excluded
MIN_INLIERS_OK = 40
MIN_INLIER_RATIO_OK = 0.25
MAX_REPROJ_OK = 2.5  # px, median reprojection error of inliers
OCCL_MIN_AREA = 0.015  # occluder must cover at least this fraction of the query
OCCL_PAD = 4  # px added around a detected occluder
COLOR_MATCH = True  # match local colour/brightness of aligned_ref to the query
COLOR_SIGMA = 40.0  # px, size of the neighbourhood used for local colour matching
COLOR_GAIN_RANGE = (0.3, 3.0)  # clamp on the local contrast gain
LOCAL_FLOW = True  # remove residual local misalignment (parallax) with optical flow
FLOW_SMOOTH = 2.0  # px, Gaussian smoothing of the flow field
FLOW_MAX_PX = 24.0  # px, cap on the local correction


def _prep_gray(img: np.ndarray) -> np.ndarray:
    """Grayscale + CLAHE so lighting changes affect features less."""
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    return cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(gray)


def _features(gray: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """SIFT on a downscaled copy, RootSIFT descriptors. Returns full-res points + descriptors."""
    s = min(1.0, WORK_SIDE / max(gray.shape[:2]))
    small = cv2.resize(gray, None, fx=s, fy=s, interpolation=cv2.INTER_AREA) if s < 1 else gray
    kps, desc = cv2.SIFT_create(nfeatures=0, contrastThreshold=0.02).detectAndCompute(small, None)
    if desc is None:
        return np.empty((0, 2), np.float32), np.empty((0, 128), np.float32)
    desc = np.sqrt(desc / (desc.sum(axis=1, keepdims=True) + 1e-7)).astype(np.float32)
    return np.float32([k.pt for k in kps]).reshape(-1, 2) / s, desc


def _match(ref_gray: np.ndarray, qry_gray: np.ndarray):
    """Ratio test + mutual nearest neighbour. Returns matched full-res points (ref, query)."""
    pr, dr = _features(ref_gray)
    pq, dq = _features(qry_gray)
    if len(pr) < 4 or len(pq) < 4:
        return pr[:0], pq[:0], len(pr), len(pq)
    bf = cv2.BFMatcher(cv2.NORM_L2)
    fwd = bf.knnMatch(dr, dq, k=2)
    back = {m.queryIdx: m.trainIdx for m in bf.match(dq, dr)}
    good = [
        m[0]
        for m in fwd
        if len(m) == 2
        and m[0].distance < RATIO * m[1].distance
        and back.get(m[0].trainIdx) == m[0].queryIdx
    ]
    ir = [m.queryIdx for m in good]
    iq = [m.trainIdx for m in good]
    return pr[ir], pq[iq], len(pr), len(pq)


def _grad(gray: np.ndarray) -> np.ndarray:
    """Normalised gradient magnitude: insensitive to brightness/contrast changes."""
    g = cv2.GaussianBlur(gray.astype(np.float32), (0, 0), 1.5)
    mag = cv2.magnitude(cv2.Sobel(g, cv2.CV_32F, 1, 0), cv2.Sobel(g, cv2.CV_32F, 0, 1))
    return mag / (mag.mean() + 1e-6)


def _refine_ecc(ref_gray, qry_gray, H, scale):
    """Refine H (ref -> query) with ECC on gradient images at the given scale.

    Returns (H, ecc_correlation) or (H, None) if ECC did not converge.
    """
    S = np.diag([scale, scale, 1.0])
    rs = cv2.resize(ref_gray, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    qs = cv2.resize(qry_gray, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    # ECC maps template (query) coords into input (reference) coords, i.e. the inverse of H.
    W = np.linalg.inv(S @ H @ np.linalg.inv(S))
    W = (W / W[2, 2]).astype(np.float32)
    crit = (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 200, 1e-6)
    try:
        cc, W = cv2.findTransformECC(_grad(qs), _grad(rs), W, cv2.MOTION_HOMOGRAPHY, crit, None, 5)
    except cv2.error:
        return H, None
    Hn = np.linalg.inv(S) @ np.linalg.inv(W.astype(np.float64)) @ S
    return Hn / Hn[2, 2], float(cc)


def _score(ref_gray, qry_gray, H, scale: float = 0.5) -> float:
    """How well ref warped by H lines up with the query: NCC of gradient images on the overlap."""
    S = np.diag([scale, scale, 1.0])
    rs = cv2.resize(ref_gray, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    qs = cv2.resize(qry_gray, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    Hs = S @ H @ np.linalg.inv(S)
    size = (qs.shape[1], qs.shape[0])
    a = cv2.warpPerspective(_grad(rs), Hs, size)
    m = cv2.warpPerspective(np.full(rs.shape, 255, np.uint8), Hs, size, flags=cv2.INTER_NEAREST)
    m = cv2.erode(m, np.ones((9, 9), np.uint8)) > 0
    if m.sum() < 1000:
        return -1.0
    a, b = a[m], _grad(qs)[m]
    a, b = a - a.mean(), b - b.mean()
    return float((a * b).sum() / (np.sqrt((a * a).sum() * (b * b).sum()) + 1e-9))


def _corner_shift(H1, H2, shape) -> float:
    h, w = shape[:2]
    c = np.float32([[0, 0], [w, 0], [w, h], [0, h]]).reshape(-1, 1, 2)
    return float(np.abs(cv2.perspectiveTransform(c, H1) - cv2.perspectiveTransform(c, H2)).max())


def _homography_sane(H: np.ndarray, ref_shape, qry_shape) -> tuple[bool, str]:
    """Reject degenerate homographies: flips, huge scale change, strong perspective."""
    if H is None or not np.all(np.isfinite(H)):
        return False, "no homography"
    A = H[:2, :2] / H[2, 2]
    det = float(np.linalg.det(A))
    if det <= 0:
        return False, "orientation flip"
    if not 0.25 < det < 4.0:
        return False, f"scale change {det:.2f}"
    h, w = ref_shape[:2]
    corners = np.float32([[0, 0], [w, 0], [w, h], [0, h]]).reshape(-1, 1, 2)
    warped = cv2.perspectiveTransform(corners, H).reshape(-1, 2)
    if not cv2.isContourConvex(warped.astype(np.float32)):
        return False, "warped reference is not convex"
    area = abs(cv2.contourArea(warped))
    qa = qry_shape[0] * qry_shape[1]
    if area < 0.2 * qa:
        return False, f"warped area too small ({area / qa:.2f} of query)"
    return True, ""


def _query_black_border(qry: np.ndarray) -> np.ndarray:
    """255 where the query has its own black (padding) border, connected to the image edge."""
    dark = (qry.max(axis=2) < 12).astype(np.uint8)
    n, lab, stats, _ = cv2.connectedComponentsWithStats(dark, connectivity=4)
    h, w = dark.shape
    out = np.zeros_like(dark)
    for i in range(1, n):
        x, y, bw, bh, area = stats[i]
        touches = x == 0 or y == 0 or x + bw == w or y + bh == h
        if touches and area > 200:
            out[lab == i] = 255
    return out


def _flat_occluders(qry: np.ndarray) -> np.ndarray:
    """255 on big uniform gray rectangles pasted over the query (synthetic occluders).

    Such a patch has almost no texture (local std < 2), no colour (B, G, R nearly equal)
    and fills its bounding box. Real PCB areas are either coloured or not rectangular.
    """
    h, w = qry.shape[:2]
    gray = cv2.cvtColor(qry, cv2.COLOR_BGR2GRAY).astype(np.float32)
    spread = qry.max(axis=2).astype(np.int16) - qry.min(axis=2)
    mean = cv2.blur(gray, (7, 7))
    std = np.sqrt(np.maximum(cv2.blur(gray * gray, (7, 7)) - mean * mean, 0))
    flat = ((std < 2.0) & (spread <= 8) & (gray > 15)).astype(np.uint8)
    flat = cv2.morphologyEx(flat, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
    n, _, stats, _ = cv2.connectedComponentsWithStats(flat, connectivity=4)
    out = np.zeros((h, w), np.uint8)
    for x, y, bw, bh, area in stats[1:]:
        if area >= OCCL_MIN_AREA * h * w and area / float(bw * bh) >= 0.9:
            p = OCCL_PAD  # the opening/std window eats a few pixels at the edges
            out[max(0, y - p) : y + bh + p, max(0, x - p) : x + bw + p] = 255
    return out


def _masked_blur(x: np.ndarray, weight: np.ndarray, sigma: float) -> np.ndarray:
    num = cv2.GaussianBlur(x * weight, (0, 0), sigma)
    den = cv2.GaussianBlur(weight, (0, 0), sigma)
    return num / np.maximum(den, 1e-3)


def _match_colors(aligned: np.ndarray, query: np.ndarray, valid: np.ndarray) -> np.ndarray:
    """Match local mean and contrast of every channel of ``aligned`` to the query.

    Statistics are taken over a Gaussian neighbourhood of ``COLOR_SIGMA`` px inside the
    valid region, so smooth lighting changes (tint, gain, broad highlights) are removed
    while small objects, which are much smaller than the neighbourhood, stay visible.
    """
    weight = (valid > 0).astype(np.float32)
    out = np.empty(aligned.shape, np.float32)
    lo, hi = COLOR_GAIN_RANGE
    for c in range(3):
        x = aligned[..., c].astype(np.float32)
        y = query[..., c].astype(np.float32)
        mx = _masked_blur(x, weight, COLOR_SIGMA)
        my = _masked_blur(y, weight, COLOR_SIGMA)
        sx = np.sqrt(np.maximum(_masked_blur(x * x, weight, COLOR_SIGMA) - mx * mx, 1.0))
        sy = np.sqrt(np.maximum(_masked_blur(y * y, weight, COLOR_SIGMA) - my * my, 1.0))
        out[..., c] = (x - mx) * np.clip(sy / sx, lo, hi) + my
    return np.clip(out, 0, 255).astype(np.uint8)


def _refine_local(aligned: np.ndarray, query: np.ndarray) -> tuple[np.ndarray, float]:
    """Warp ``aligned`` by a smoothed, capped DIS optical flow towards the query.

    The homography fits one plane; tall components and board bending leave a few pixels
    of local shift. Returns the refined image and the median correction in pixels.
    """
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    ga = clahe.apply(cv2.cvtColor(aligned, cv2.COLOR_BGR2GRAY))
    gq = clahe.apply(cv2.cvtColor(query, cv2.COLOR_BGR2GRAY))
    dis = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM)
    flow = dis.calc(gq, ga, None)  # for every query pixel: where to sample in aligned
    for i in (0, 1):
        flow[..., i] = cv2.GaussianBlur(cv2.medianBlur(flow[..., i], 5), (0, 0), FLOW_SMOOTH)
    mag = np.linalg.norm(flow, axis=2)
    flow *= np.minimum(1.0, FLOW_MAX_PX / np.maximum(mag, 1e-6))[..., None]
    h, w = ga.shape
    xx, yy = np.meshgrid(np.arange(w, dtype=np.float32), np.arange(h, dtype=np.float32))
    refined = cv2.remap(
        aligned, xx + flow[..., 0], yy + flow[..., 1], cv2.INTER_LINEAR, cv2.BORDER_REPLICATE
    )
    return refined, float(np.median(np.minimum(mag, FLOW_MAX_PX)))


def align_with_details(reference: np.ndarray, query: np.ndarray) -> tuple[AlignmentResult, dict]:
    """Like :func:`align`, plus a JSON-serialisable dict of diagnostics."""
    ref, qry = reference, query
    h, w = qry.shape[:2]
    status: dict = {"status": "failed", "reason": ""}

    ref_g, qry_g = _prep_gray(ref), _prep_gray(qry)
    pr, pq, nkr, nkq = _match(ref_g, qry_g)
    status.update(kp_ref=nkr, kp_query=nkq, matches=int(len(pr)))
    H = None
    if len(pr) >= 8:
        H, inl = cv2.findHomography(
            pr, pq, cv2.USAC_MAGSAC, RANSAC_THRESH, maxIters=10000, confidence=0.999
        )
    if H is None:
        status["reason"] = "not enough matches for a homography"
        return _result(np.zeros_like(qry), np.zeros((h, w), np.uint8), status), status

    inl = inl.ravel().astype(bool)
    proj = cv2.perspectiveTransform(pr[inl].reshape(-1, 1, 2), H).reshape(-1, 2)
    err = np.linalg.norm(proj - pq[inl], axis=1)
    n_inl = int(inl.sum())
    ratio = n_inl / max(len(pr), 1)
    reproj = float(np.median(err)) if n_inl else float("inf")

    # Candidate 2: the feature homography refined by ECC. Keep whichever lines up better.
    method, score = "features", _score(ref_g, qry_g, H)
    if _homography_sane(H, ref.shape, qry.shape)[0]:
        He, ecc_cc = H, None
        for sc in ECC_SCALES:
            Hn, cc = _refine_ecc(ref_g, qry_g, He, sc)
            if cc is not None and _corner_shift(H, Hn, ref.shape) < MAX_ECC_SHIFT:
                He, ecc_cc = Hn, cc
        if ecc_cc is not None:
            score_e = _score(ref_g, qry_g, He)
            if score_e > score:
                H, method, score = He, "features+ecc", score_e
    sane, why = _homography_sane(H, ref.shape, qry.shape)
    status.update(
        inliers=n_inl,
        inlier_ratio=round(ratio, 3),
        reproj_median_px=round(reproj, 3),
        method=method,
        grad_ncc=round(score, 4),
        homography=np.round(H, 6).tolist(),
    )

    aligned = cv2.warpPerspective(
        ref, H, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0
    )
    foot = cv2.warpPerspective(
        np.full(ref.shape[:2], 255, np.uint8), H, (w, h), flags=cv2.INTER_NEAREST, borderValue=0
    )
    if ERODE_PX > 0:
        k = np.ones((2 * ERODE_PX + 1, 2 * ERODE_PX + 1), np.uint8)
        foot = cv2.erode(foot, k, borderType=cv2.BORDER_CONSTANT, borderValue=0)
    border = _query_black_border(qry)
    occl = _flat_occluders(qry)
    valid = foot.copy()
    valid[border > 0] = 0
    valid[occl > 0] = 0
    if sane and COLOR_MATCH:
        aligned = _match_colors(aligned, qry, valid)
    if sane and LOCAL_FLOW:
        aligned, flow_px = _refine_local(aligned, qry)
        status.update(local_flow_median_px=round(flow_px, 2))
    aligned[foot == 0] = 0
    status.update(
        valid_fraction=round(float((valid > 0).mean()), 4),
        occluder_fraction=round(float((occl > 0).mean()), 4),
    )

    if not sane:
        status.update(status="failed", reason=why)
    elif n_inl >= MIN_INLIERS_OK and ratio >= MIN_INLIER_RATIO_OK and reproj <= MAX_REPROJ_OK:
        status.update(status="ok")
    else:
        status.update(status="uncertain", reason="few inliers or high reprojection error")
    return _result(aligned, valid, status), status


def _result(aligned: np.ndarray, valid: np.ndarray, status: dict) -> AlignmentResult:
    return AlignmentResult(
        aligned_reference=aligned,
        valid_mask=valid,
        status=AlignStatus(status["status"]),
        reason=status.get("reason", ""),
    )


def align(reference: np.ndarray, query: np.ndarray) -> AlignmentResult:
    """Warp ``reference`` into the frame of ``query`` (``roi.contracts.Aligner``).

    Both inputs are BGR uint8 images. ``valid_mask`` is 255 where the two images are
    comparable and 0 outside the warped reference, on black query borders and on flat gray
    occluders. ``status`` is ``failed`` for a degenerate homography and ``uncertain`` when
    the match is weak.
    """
    return align_with_details(reference, query)[0]
