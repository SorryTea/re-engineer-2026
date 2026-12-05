"""Optional CPU-only candidate verifier.

Runs a frozen pretrained image feature extractor on paired crops taken from
the aligned reference and the query, scoring each retained detector component
by cosine similarity in feature space. The pipeline runs without this module;
importing it does not require torchvision.

Install the optional backend with ``uv sync --extra verify``. Without the
extras, :func:`is_available` returns False and :func:`verify_candidates`
reports every candidate as ``unverified`` with ``reason="backend-unavailable"``,
so the diagnostics file still has a complete per-pair record.

The verifier only records diagnostics; it does not change detector decisions,
masks or ``results.json``. First-pass semantics: high cosine similarity means
the two crops look like the same patch (likely a misalignment or lighting
false alarm); low cosine similarity means the crops differ structurally.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import cv2
import numpy as np

from roi.detect import Candidate

_IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
_IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)
_INPUT_SIZE = 224
_DEFAULT_PAD = 16
_DEFAULT_MIN_COVERAGE = 0.5


@dataclass
class VerificationRecord:
    """One per retained candidate component."""

    bbox: tuple[int, int, int, int]  # padded (x, y, w, h) in query coordinates
    raw_bbox: tuple[int, int, int, int]  # pre-padding bbox from the detector
    area: int
    coverage: float  # padded-crop fraction inside valid_mask
    peak: int  # peak intensity residual inside the component (from the detector)
    similarity: float | None
    status: str  # "scored", "unverified"
    reason: str


def is_available() -> bool:
    """True iff the torchvision backend can be imported."""
    try:
        import torch  # noqa: F401
        import torchvision  # noqa: F401
    except ImportError:
        return False
    return True


def pad_bbox(
    bbox: tuple[int, int, int, int], pad: int, shape: tuple[int, int]
) -> tuple[int, int, int, int]:
    """Return ``bbox`` padded by ``pad`` and clipped to ``(H, W)``."""
    h, w = shape
    x, y, bw, bh = bbox
    x0 = max(0, x - pad)
    y0 = max(0, y - pad)
    x1 = min(w, x + bw + pad)
    y1 = min(h, y + bh + pad)
    return x0, y0, x1 - x0, y1 - y0


def crop(image: np.ndarray, bbox: tuple[int, int, int, int]) -> np.ndarray:
    x, y, w, h = bbox
    return image[y : y + h, x : x + w]


def coverage_in(valid_mask: np.ndarray, bbox: tuple[int, int, int, int]) -> float:
    """Mean of ``valid_mask > 0`` inside ``bbox``."""
    region = crop(valid_mask, bbox)
    if region.size == 0:
        return 0.0
    return float((region > 0).mean())


class _MobileNetBackend:
    """Frozen MobileNetV3-Small feature extractor; CPU-only by default.

    Encodes a batch of BGR uint8 crops into L2-normalised 576-dim embeddings.
    The weights are IMAGENET1K_V1 (auto-downloaded to the torch cache on first
    use; ~10 MB). No training, no fine-tuning, no gradient tracking.
    """

    name = "mobilenet_v3_small_imagenet1k_v1"

    def __init__(self) -> None:  # pragma: no cover - requires optional extras
        import torch
        from torchvision.models import MobileNet_V3_Small_Weights, mobilenet_v3_small

        self._torch = torch
        weights = MobileNet_V3_Small_Weights.IMAGENET1K_V1
        model = mobilenet_v3_small(weights=weights)
        model.eval()
        for param in model.parameters():
            param.requires_grad_(False)
        self._features = model.features
        self._pool = torch.nn.AdaptiveAvgPool2d(1)

    def encode(self, crops: list[np.ndarray]) -> np.ndarray:  # pragma: no cover
        if not crops:
            return np.zeros((0, 576), dtype=np.float32)
        batch = np.stack([self._preprocess(c) for c in crops], axis=0)
        x = self._torch.from_numpy(batch)
        with self._torch.inference_mode():
            feats = self._pool(self._features(x)).flatten(1).cpu().numpy()
        norms = np.linalg.norm(feats, axis=1, keepdims=True)
        return feats / np.clip(norms, 1e-8, None)

    @staticmethod
    def _preprocess(image: np.ndarray) -> np.ndarray:  # pragma: no cover
        resized = cv2.resize(image, (_INPUT_SIZE, _INPUT_SIZE), interpolation=cv2.INTER_AREA)
        rgb = cv2.cvtColor(resized, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
        rgb = (rgb - _IMAGENET_MEAN) / _IMAGENET_STD
        return np.transpose(rgb, (2, 0, 1))  # CHW


def load_backend() -> Any:
    """Load the default MobileNetV3-Small backend; raises if extras missing."""
    if not is_available():
        raise RuntimeError("roi.verify backend unavailable; install extras: uv sync --extra verify")
    return _MobileNetBackend()


def verify_candidates(
    aligned_reference: np.ndarray,
    query: np.ndarray,
    valid_mask: np.ndarray,
    candidates: tuple[Candidate, ...],
    *,
    backend: Any | None,
    pad: int = _DEFAULT_PAD,
    min_coverage: float = _DEFAULT_MIN_COVERAGE,
) -> list[VerificationRecord]:
    """Score each candidate's aligned-ref vs. query crop.

    Candidates whose padded crop has comparable coverage below ``min_coverage``
    are recorded as ``unverified`` with ``reason="low-coverage"``. When
    ``backend`` is None, every candidate is recorded as ``unverified`` with
    ``reason="backend-unavailable"`` — useful to still emit the geometry
    diagnostics without installing extras.
    """
    h, w = query.shape[:2]
    shape = (h, w)
    records: list[VerificationRecord] = []
    to_score: list[int] = []
    ref_crops: list[np.ndarray] = []
    qry_crops: list[np.ndarray] = []
    for cand in candidates:
        padded = pad_bbox(cand.bbox, pad, shape)
        cov = coverage_in(valid_mask, padded)
        rec = VerificationRecord(
            bbox=padded,
            raw_bbox=cand.bbox,
            area=cand.area,
            coverage=cov,
            peak=cand.peak,
            similarity=None,
            status="unverified",
            reason="",
        )
        if backend is None:
            rec.reason = "backend-unavailable"
            records.append(rec)
            continue
        if cov < min_coverage:
            rec.reason = f"low-coverage ({cov:.3f} < {min_coverage})"
            records.append(rec)
            continue
        ref_crops.append(crop(aligned_reference, padded))
        qry_crops.append(crop(query, padded))
        to_score.append(len(records))
        records.append(rec)

    if backend is not None and to_score:
        all_crops = ref_crops + qry_crops
        embeddings = backend.encode(all_crops)
        n = len(ref_crops)
        ref_emb = embeddings[:n]
        qry_emb = embeddings[n:]
        sims = (ref_emb * qry_emb).sum(axis=1)
        for idx, sim in zip(to_score, sims, strict=True):
            records[idx].similarity = float(sim)
            records[idx].status = "scored"
            records[idx].reason = ""
    return records
