"""Ground-truth stand-ins for alignment and detection.

They let integration, overlays and the demo be built against correct-looking outputs
before the real modules work. Only usable where ``ground_truth.json`` exists, i.e.
never on the jury's hidden pairs.
"""

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from roi.contracts import (
    MASK_ON,
    Aligner,
    AlignmentResult,
    AlignStatus,
    DetectionResult,
    Detector,
)
from roi.io import PairInput, read_mask
from roi.pipeline import AlignerFactory, DetectorFactory
from roi.stubs import identity_align


@dataclass(frozen=True)
class GroundTruthMasks:
    change_mask: Path
    valid_mask: Path


def load_ground_truth_masks(path: Path) -> dict[str, GroundTruthMasks]:
    """Read mask paths from ``ground_truth.json``, resolved relative to the JSON file."""
    entries = json.loads(Path(path).read_text(encoding="utf-8"))
    base_dir = Path(path).parent
    return {
        str(entry["id"]): GroundTruthMasks(
            change_mask=base_dir / entry["change_mask"],
            valid_mask=base_dir / entry["valid_mask"],
        )
        for entry in entries
    }


def oracle_aligner_factory(masks: dict[str, GroundTruthMasks]) -> AlignerFactory:
    """Identity alignment paired with the ground-truth comparability mask."""

    def make(pair: PairInput) -> Aligner:
        valid_mask = read_mask(_lookup(masks, pair.id).valid_mask)

        def align(reference: np.ndarray, query: np.ndarray) -> AlignmentResult:
            return AlignmentResult(
                aligned_reference=identity_align(reference, query).aligned_reference,
                valid_mask=valid_mask,
                status=AlignStatus.OK,
                reason="oracle: ground-truth valid mask",
            )

        return align

    return make


def oracle_detector_factory(masks: dict[str, GroundTruthMasks]) -> DetectorFactory:
    """Return the ground-truth change mask as the detection result."""

    def make(pair: PairInput) -> Detector:
        change_mask = read_mask(_lookup(masks, pair.id).change_mask)
        has_change = bool((change_mask == MASK_ON).any())

        def detect(
            aligned_reference: np.ndarray, query: np.ndarray, valid_mask: np.ndarray
        ) -> DetectionResult:
            return DetectionResult(
                change_mask=change_mask, has_change=has_change, score=float(has_change)
            )

        return detect

    return make


def _lookup(masks: dict[str, GroundTruthMasks], pair_id: str) -> GroundTruthMasks:
    if pair_id not in masks:
        raise KeyError(f"no ground truth for pair {pair_id}")
    return masks[pair_id]
