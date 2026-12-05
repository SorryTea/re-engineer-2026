"""Run alignment and detection over pairs and save outputs in the agreed layout.

Stages are passed as factories (``PairInput -> stage``) so per-pair stand-ins, such as
the ground-truth oracle, plug in the same way as the real modules.

Failure policy (provisional until the team confirms it): when a pair raises or the
aligner reports ``FAILED``, both masks are written as all-zero, ``has_change`` is
``False`` and the status is ``failed``. One broken pair never stops the batch.

Decision policy: the saved change mask always agrees with ``has_change``. When the
detector decides "no change", the change mask is written as all-zero and the score
is 0, whatever pixels the detector marked, so a mask-based score never counts them.
"""

import logging
import time
from collections.abc import Callable, Iterable
from dataclasses import replace
from pathlib import Path

import numpy as np

from roi.contracts import MASK_OFF, MASK_ON, Aligner, AlignStatus, Detector, clip_to_valid
from roi.io import PairInput, PairRecord, read_image, save_pair_masks, write_results

logger = logging.getLogger(__name__)

AlignerFactory = Callable[[PairInput], Aligner]
DetectorFactory = Callable[[PairInput], Detector]


def run_pipeline(
    pairs: Iterable[PairInput],
    out_dir: Path,
    make_aligner: AlignerFactory,
    make_detector: DetectorFactory,
) -> tuple[PairRecord, ...]:
    """Process every pair, write its masks and ``results.json``; return the records."""
    records = tuple(run_pair(pair, out_dir, make_aligner, make_detector) for pair in pairs)
    write_results(out_dir, list(records))
    return records


def run_pair(
    pair: PairInput,
    out_dir: Path,
    make_aligner: AlignerFactory,
    make_detector: DetectorFactory,
) -> PairRecord:
    """Process one pair; any exception becomes a ``failed`` record instead of propagating."""
    started = time.perf_counter()
    try:
        record = _process(pair, out_dir, make_aligner(pair), make_detector(pair))
    except Exception as error:  # a broken pair must not stop the batch
        logger.exception("pair %s failed", pair.id)
        record = _failure_record(pair, out_dir, f"{type(error).__name__}: {error}")
    return replace(record, runtime_s=round(time.perf_counter() - started, 3))


def _process(pair: PairInput, out_dir: Path, aligner: Aligner, detector: Detector) -> PairRecord:
    reference = read_image(pair.reference)
    query = read_image(pair.query)
    shape = query.shape[:2]

    alignment = aligner(reference, query)
    if alignment.status is AlignStatus.FAILED:
        return _empty_record(pair, out_dir, shape, alignment.reason or "alignment failed")

    detection = detector(alignment.aligned_reference, query, alignment.valid_mask)
    if detection.has_change:
        change_mask = _clip_with_warning(pair.id, detection.change_mask, alignment.valid_mask)
    else:
        change_mask = np.full(shape, MASK_OFF, dtype=np.uint8)
    change_rel, valid_rel = save_pair_masks(
        out_dir, pair.id, change_mask, alignment.valid_mask, shape
    )
    return PairRecord(
        id=pair.id,
        has_change=detection.has_change,
        status=alignment.status,
        score=detection.score if detection.has_change else 0.0,
        change_mask=change_rel,
        valid_mask=valid_rel,
        reason=alignment.reason,
    )


def _clip_with_warning(pair_id: str, change_mask: np.ndarray, valid_mask: np.ndarray) -> np.ndarray:
    clipped = clip_to_valid(change_mask, valid_mask)
    removed = np.count_nonzero((change_mask == MASK_ON) & (clipped == MASK_OFF))
    if removed:
        logger.warning("pair %s: clipped %d change pixels outside valid_mask", pair_id, removed)
    return clipped


def _failure_record(pair: PairInput, out_dir: Path, reason: str) -> PairRecord:
    try:
        shape = read_image(pair.query).shape[:2]
    except (FileNotFoundError, ValueError):
        return _record(pair, AlignStatus.FAILED, reason, change_mask="", valid_mask="")
    return _empty_record(pair, out_dir, shape, reason)


def _empty_record(
    pair: PairInput, out_dir: Path, shape: tuple[int, ...], reason: str
) -> PairRecord:
    empty = np.full(shape, MASK_OFF, dtype=np.uint8)
    change_rel, valid_rel = save_pair_masks(out_dir, pair.id, empty, empty, shape)
    return _record(pair, AlignStatus.FAILED, reason, change_mask=change_rel, valid_mask=valid_rel)


def _record(
    pair: PairInput, status: AlignStatus, reason: str, *, change_mask: str, valid_mask: str
) -> PairRecord:
    return PairRecord(
        id=pair.id,
        has_change=False,
        status=status,
        score=0.0,
        change_mask=change_mask,
        valid_mask=valid_mask,
        reason=reason,
    )
