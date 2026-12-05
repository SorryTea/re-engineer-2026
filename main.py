"""Run the Reality or Illusion pipeline: align, detect and save outputs for every pair.

Example::

    uv run python main.py --inputs REalityOrIlusion/inputs.json --out outputs/

Stage choices:
- ``--aligner``: ``stub`` (identity, until align lands), ``oracle`` (ground-truth
  valid mask) or ``real`` (``roi.align.align``).
- ``--detector``: ``real`` (``roi.detect.detect``), ``empty`` (all-zero baseline) or
  ``oracle`` (ground-truth change mask).
"""

import argparse
import importlib
import logging
import sys
from pathlib import Path

from roi.contracts import Aligner
from roi.detect import detect as real_detect
from roi.io import PairInput, PairRecord, load_pairs
from roi.oracle import (
    GroundTruthMasks,
    load_ground_truth_masks,
    oracle_aligner_factory,
    oracle_detector_factory,
)
from roi.pipeline import AlignerFactory, DetectorFactory, run_pipeline
from roi.stubs import empty_detect, identity_align

DEFAULT_INPUTS = Path("REalityOrIlusion/inputs.json")
DEFAULT_OUT = Path("outputs")
GROUND_TRUTH_FILENAME = "ground_truth.json"
REAL_ALIGNER_MODULES = ("roi.align", "align")
EXIT_USAGE_ERROR = 2

logger = logging.getLogger("roi")


class StageUnavailableError(RuntimeError):
    """Raised when a requested pipeline stage has not been implemented yet."""


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--inputs", type=Path, default=DEFAULT_INPUTS, help="inputs.json path")
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT, help="output directory")
    parser.add_argument("--ids", nargs="+", help="only process these pair ids")
    parser.add_argument("--aligner", choices=("stub", "oracle", "real"), default="stub")
    parser.add_argument("--detector", choices=("real", "empty", "oracle"), default="real")
    parser.add_argument(
        "--ground-truth",
        type=Path,
        help=f"ground truth for oracle stages (default: {GROUND_TRUTH_FILENAME} next to inputs)",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    try:
        pairs = select_pairs(load_pairs(args.inputs), args.ids)
        make_aligner, make_detector = build_stages(args)
    except (OSError, ValueError, KeyError, StageUnavailableError) as error:
        logger.error("%s", error)
        return EXIT_USAGE_ERROR

    records = run_pipeline(pairs, args.out, make_aligner, make_detector)
    print_summary(records, args.out)
    return 0


def select_pairs(pairs: tuple[PairInput, ...], ids: list[str] | None) -> tuple[PairInput, ...]:
    if not ids:
        return pairs
    unknown = sorted(set(ids) - {pair.id for pair in pairs})
    if unknown:
        raise ValueError(f"unknown pair ids: {', '.join(unknown)}")
    return tuple(pair for pair in pairs if pair.id in ids)


def build_stages(args: argparse.Namespace) -> tuple[AlignerFactory, DetectorFactory]:
    uses_oracle = "oracle" in (args.aligner, args.detector)
    ground_truth = args.ground_truth or args.inputs.parent / GROUND_TRUTH_FILENAME
    masks = load_ground_truth_masks(ground_truth) if uses_oracle else {}
    return aligner_factory(args.aligner, masks), detector_factory(args.detector, masks)


def aligner_factory(choice: str, masks: dict[str, GroundTruthMasks]) -> AlignerFactory:
    if choice == "oracle":
        return oracle_aligner_factory(masks)
    aligner = load_real_aligner() if choice == "real" else identity_align
    return lambda _pair: aligner


def detector_factory(choice: str, masks: dict[str, GroundTruthMasks]) -> DetectorFactory:
    if choice == "oracle":
        return oracle_detector_factory(masks)
    detector = real_detect if choice == "real" else empty_detect
    return lambda _pair: detector


def load_real_aligner() -> Aligner:
    for module_name in REAL_ALIGNER_MODULES:
        try:
            return importlib.import_module(module_name).align
        except (ImportError, AttributeError):
            continue
    raise StageUnavailableError(
        "no align(reference, query) found in roi/align.py or align.py yet; use --aligner stub"
    )


def print_summary(records: tuple[PairRecord, ...], out_dir: Path) -> None:
    for record in records:
        decision = "CHANGE" if record.has_change else "no change"
        print(
            f"{record.id:<12} {decision:<10} {record.status.value:<10} "
            f"score={record.score:.4f} {record.runtime_s:>6.2f}s  {record.reason}"
        )
    print(f"{len(records)} pairs -> {out_dir / 'results.json'}")


if __name__ == "__main__":
    sys.exit(main())
