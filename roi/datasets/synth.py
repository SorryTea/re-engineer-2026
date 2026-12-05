"""Deterministic generator of reference/query pairs that mimic the organizers' pairs.

Input: a clean reference image, a query image (clean or with a real modification) and,
for modified queries, the modification mask. Both images must already be registered to
each other (MPI-PCB ``original_aligned`` is). The reference stays as captured; the query
gets the "apparent" changes the hackathon data shows:

- a random homography (black border outside the warped frame -> excluded from valid_mask);
  with ``geometry="aligned"`` it is skipped, which tests detection alone,
- global gain, gamma and a colour tint, a smooth illumination gradient,
- specular highlights (bright blobs; they stay in valid_mask and are NOT change),
- defocus blur and sensor noise,
- flat gray occluders (excluded from valid_mask).

Ground truth follows ``REalityOrIlusion/README.txt``: masks are in QUERY coordinates,
``change_mask`` is the warped modification mask clipped to ``valid_mask``.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field

import cv2
import numpy as np

from roi.contracts import MASK_OFF, MASK_ON, validate_mask_pair

TARGET_SIZE = (2048, 1408)  # (width, height) of the hackathon pairs

SCENARIO_MILD = "mild"
SCENARIO_APPARENT = "apparent"
SCENARIO_OCCLUDED = "occluded"
SCENARIOS = (SCENARIO_MILD, SCENARIO_APPARENT, SCENARIO_OCCLUDED)

GEOMETRY_WARPED = "warped"  # synthetic homography: evaluates alignment + detection
GEOMETRY_ALIGNED = "aligned"  # identity: evaluates detection alone on registered images
GEOMETRIES = (GEOMETRY_WARPED, GEOMETRY_ALIGNED)


@dataclass(frozen=True)
class Strength:
    corner_jitter: float  # max corner displacement, fraction of the image side
    rotation_deg: float
    scale: tuple[float, float]
    gain: tuple[float, float]
    gamma: tuple[float, float]
    tint: float  # max per-channel gain deviation
    gradient: float  # max illumination change across the frame
    highlights: tuple[int, int]  # min/max number of specular blobs
    blur_prob: float
    blur_sigma: tuple[float, float]
    noise_sigma: tuple[float, float]


MILD = Strength(
    corner_jitter=0.015,
    rotation_deg=2.0,
    scale=(0.97, 1.03),
    gain=(0.9, 1.1),
    gamma=(0.95, 1.05),
    tint=0.04,
    gradient=0.1,
    highlights=(0, 0),
    blur_prob=0.1,
    blur_sigma=(0.5, 1.0),
    noise_sigma=(0.5, 2.0),
)
APPARENT = Strength(
    corner_jitter=0.07,
    rotation_deg=8.0,
    scale=(0.85, 1.05),
    gain=(0.65, 1.35),
    gamma=(0.75, 1.3),
    tint=0.18,
    gradient=0.35,
    highlights=(0, 3),
    blur_prob=0.35,
    blur_sigma=(1.5, 3.5),
    noise_sigma=(1.0, 4.0),
)


@dataclass
class PairSample:
    reference: np.ndarray
    query: np.ndarray
    change_mask: np.ndarray
    valid_mask: np.ndarray
    has_change: bool
    category: str
    params: dict = field(default_factory=dict)


def make_pair(
    reference: np.ndarray,
    query: np.ndarray,
    defect_mask: np.ndarray | None,
    rng: np.random.Generator,
    scenario: str,
    *,
    size: tuple[int, int] = TARGET_SIZE,
    min_change_px: int = 50,
    geometry: str = GEOMETRY_WARPED,
) -> PairSample:
    """Build one pair. ``defect_mask`` is in ``query`` coordinates (None for a clean query)."""
    if scenario not in SCENARIOS:
        raise ValueError(f"unknown scenario {scenario!r}")
    if geometry not in GEOMETRIES:
        raise ValueError(f"unknown geometry {geometry!r}")
    width, height = size
    ref = cv2.resize(reference, size, interpolation=cv2.INTER_AREA)
    qry = cv2.resize(query, size, interpolation=cv2.INTER_AREA)
    defect = np.zeros((height, width), np.uint8)
    if defect_mask is not None:
        resized = cv2.resize(defect_mask, size, interpolation=cv2.INTER_AREA)
        defect = np.where(resized > 127, MASK_ON, MASK_OFF).astype(np.uint8)

    strength = APPARENT if scenario == SCENARIO_APPARENT else MILD
    params: dict = {"scenario": scenario, "geometry": geometry, "strength": asdict(strength)}

    homography = random_homography(rng, size, strength)  # drawn always: same rng stream
    if geometry == GEOMETRY_ALIGNED:
        homography = np.eye(3)
    params["homography"] = homography.round(6).tolist()
    warped = cv2.warpPerspective(
        qry, homography, size, flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT
    )
    footprint = cv2.warpPerspective(
        np.full((height, width), 255, np.uint8), homography, size, flags=cv2.INTER_NEAREST
    )
    if geometry == GEOMETRY_WARPED:
        footprint = cv2.erode(footprint, np.ones((5, 5), np.uint8))
    change = cv2.warpPerspective(defect, homography, size, flags=cv2.INTER_NEAREST)

    out, photo = apply_photometric(warped, rng, strength)
    params.update(photo)

    valid = footprint.copy()
    if scenario == SCENARIO_OCCLUDED:
        out, occluders = add_occluders(out, footprint, rng, prefer=change)
        params["occluders"] = occluders
        for x, y, w, h, _gray in occluders:
            valid[y : y + h, x : x + w] = MASK_OFF
    out[footprint == MASK_OFF] = 0

    valid = np.where(valid > 127, MASK_ON, MASK_OFF).astype(np.uint8)
    change = np.where((change > 127) & (valid == MASK_ON), MASK_ON, MASK_OFF).astype(np.uint8)
    validate_mask_pair(change, valid, (height, width))

    visible = int(np.count_nonzero(change))
    has_change = visible >= min_change_px
    if not has_change:
        change[:] = MASK_OFF
    params["defect_px_visible"] = visible
    params["defect_hidden"] = bool(defect.any() and not has_change)
    return PairSample(
        reference=ref,
        query=out,
        change_mask=change,
        valid_mask=valid,
        has_change=has_change,
        category=category_for(scenario, has_change),
        params=params,
    )


def category_for(scenario: str, has_change: bool) -> str:
    """Map to the categories used in the hackathon ``ground_truth.json``."""
    if scenario == SCENARIO_OCCLUDED:
        return "limited_visibility"
    if not has_change:
        return "apparent_change"
    return "physical_and_apparent" if scenario == SCENARIO_APPARENT else "physical_change"


def random_homography(
    rng: np.random.Generator, size: tuple[int, int], strength: Strength
) -> np.ndarray:
    width, height = size
    corners = np.float32([[0, 0], [width, 0], [width, height], [0, height]])
    center = np.float32([width / 2, height / 2])
    angle = np.deg2rad(rng.uniform(-strength.rotation_deg, strength.rotation_deg))
    scale = rng.uniform(*strength.scale)
    rot = np.float32([[np.cos(angle), -np.sin(angle)], [np.sin(angle), np.cos(angle)]]) * scale
    moved = (corners - center) @ rot.T + center
    jitter = rng.uniform(-1, 1, size=(4, 2)) * strength.corner_jitter * np.float32([width, height])
    shift = rng.uniform(-0.5, 0.5, size=2) * strength.corner_jitter * np.float32([width, height])
    dst = (moved + jitter + shift).astype(np.float32)
    return cv2.getPerspectiveTransform(corners, dst)


def apply_photometric(
    image: np.ndarray, rng: np.random.Generator, strength: Strength
) -> tuple[np.ndarray, dict]:
    height, width = image.shape[:2]
    img = image.astype(np.float32) / 255.0
    gain = rng.uniform(*strength.gain)
    gamma = rng.uniform(*strength.gamma)
    tint = 1.0 + rng.uniform(-strength.tint, strength.tint, size=3)
    img = np.power(np.clip(img * gain, 0, 1), gamma) * tint.astype(np.float32)

    direction = rng.uniform(0, 2 * np.pi)
    amount = rng.uniform(0, strength.gradient)
    ys, xs = np.mgrid[0:height, 0:width].astype(np.float32)
    ramp = np.cos(direction) * (xs / width - 0.5) + np.sin(direction) * (ys / height - 0.5)
    img *= (1.0 + amount * ramp)[..., None]

    n_high = int(rng.integers(strength.highlights[0], strength.highlights[1] + 1))
    highlights = []
    for _ in range(n_high):
        cx, cy = rng.uniform(0.1, 0.9) * width, rng.uniform(0.1, 0.9) * height
        sx, sy = rng.uniform(0.02, 0.08) * width, rng.uniform(0.02, 0.08) * height
        amp = rng.uniform(0.25, 0.6)
        blob = np.exp(-(((xs - cx) / sx) ** 2 + ((ys - cy) / sy) ** 2) / 2)
        img += (amp * blob)[..., None]
        highlights.append([round(cx), round(cy), round(sx), round(sy), round(amp, 3)])

    img = np.clip(img, 0, 1) * 255.0
    blur = 0.0
    if rng.random() < strength.blur_prob:
        blur = float(rng.uniform(*strength.blur_sigma))
        img = cv2.GaussianBlur(img, (0, 0), sigmaX=blur, sigmaY=blur)
    noise = float(rng.uniform(*strength.noise_sigma))
    img += rng.normal(0, noise, size=img.shape).astype(np.float32)
    out = np.clip(img, 0, 255).astype(np.uint8)
    params = {
        "gain": round(float(gain), 4),
        "gamma": round(float(gamma), 4),
        "tint": tint.round(4).tolist(),
        "gradient": [round(float(direction), 4), round(float(amount), 4)],
        "highlights": highlights,
        "blur_sigma": round(blur, 3),
        "noise_sigma": round(noise, 3),
    }
    return out, params


def add_occluders(
    image: np.ndarray,
    footprint: np.ndarray,
    rng: np.random.Generator,
    prefer: np.ndarray | None = None,
    max_tries: int = 50,
) -> tuple[np.ndarray, list[list[int]]]:
    """Paste 1-2 flat gray rectangles inside the frame.

    With probability 0.5 the first occluder is placed over part of the defect (if any),
    so "limited visibility" covers partially and fully hidden defects.
    """
    height, width = image.shape[:2]
    out = image.copy()
    occluders: list[list[int]] = []
    count = int(rng.integers(1, 3))
    defect_pts = np.argwhere(prefer > 0) if prefer is not None else np.empty((0, 2))
    for i in range(count):
        side = int(rng.uniform(0.08, 0.16) * width)
        w = side
        h = int(side * rng.uniform(0.7, 1.3))
        gray = int(rng.integers(90, 171))
        for _ in range(max_tries):
            if i == 0 and len(defect_pts) and rng.random() < 0.5:
                cy, cx = defect_pts[rng.integers(len(defect_pts))]
                x = int(np.clip(cx - rng.uniform(0.2, 0.8) * w, 0, width - w))
                y = int(np.clip(cy - rng.uniform(0.2, 0.8) * h, 0, height - h))
            else:
                x = int(rng.integers(0, width - w))
                y = int(rng.integers(0, height - h))
            if footprint[y : y + h, x : x + w].mean() > 0.9 * 255:
                break
        out[y : y + h, x : x + w] = gray
        occluders.append([x, y, w, h, gray])
    return out, occluders
