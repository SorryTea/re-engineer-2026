"""Load pair lists and images; write masks and ``results.json`` in the agreed layout.

Output layout (paths in ``results.json`` are relative to the output directory)::

    <out_dir>/results.json
    <out_dir>/<pair_id>/change_mask.png
    <out_dir>/<pair_id>/valid_mask.png
"""

import json
import re
from dataclasses import asdict, dataclass
from pathlib import Path

import cv2
import numpy as np

from roi.contracts import AlignStatus, validate_mask, validate_mask_pair

# TEAM STANDARD: the dataset lives in REalityOrIlusion/ at the repository root (gitignored),
# with inputs.json and ground_truth.json directly inside it. Every script and test must
# import these constants instead of hardcoding its own path.
DATA_DIR = Path("REalityOrIlusion")
INPUTS_PATH = DATA_DIR / "inputs.json"
GROUND_TRUTH_PATH = DATA_DIR / "ground_truth.json"

RESULTS_FILENAME = "results.json"
CHANGE_MASK_FILENAME = "change_mask.png"
VALID_MASK_FILENAME = "valid_mask.png"

_PAIR_ID_PATTERN = re.compile(r"^[A-Za-z0-9_-]+$")
_REQUIRED_INPUT_KEYS = ("id", "reference", "query")


@dataclass(frozen=True)
class PairInput:
    id: str
    reference: Path
    query: Path


@dataclass(frozen=True)
class PairRecord:
    """One entry of ``results.json``; key names match ``ground_truth.json`` where shared."""

    id: str
    has_change: bool
    status: AlignStatus
    score: float
    change_mask: str
    valid_mask: str
    reason: str = ""
    runtime_s: float = 0.0


def load_pairs(inputs_path: Path) -> tuple[PairInput, ...]:
    """Read ``inputs.json``; image paths are resolved relative to the JSON file."""
    entries = json.loads(Path(inputs_path).read_text(encoding="utf-8"))
    if not isinstance(entries, list):
        raise ValueError(f"{inputs_path}: expected a list of pairs")

    base_dir = Path(inputs_path).parent
    pairs = tuple(_parse_pair(entry, base_dir, index) for index, entry in enumerate(entries))

    ids = [pair.id for pair in pairs]
    duplicates = sorted({pair_id for pair_id in ids if ids.count(pair_id) > 1})
    if duplicates:
        raise ValueError(f"{inputs_path}: duplicate pair ids {duplicates}")
    return pairs


def _parse_pair(entry: object, base_dir: Path, index: int) -> PairInput:
    if not isinstance(entry, dict):
        raise ValueError(f"pair #{index}: expected an object")
    missing = [key for key in _REQUIRED_INPUT_KEYS if key not in entry]
    if missing:
        raise ValueError(f"pair #{index}: missing keys {missing}")
    pair_id = str(entry["id"])
    if not _PAIR_ID_PATTERN.fullmatch(pair_id):
        raise ValueError(f"pair #{index}: invalid id {pair_id!r}")
    return PairInput(
        id=pair_id,
        reference=base_dir / entry["reference"],
        query=base_dir / entry["query"],
    )


def read_image(path: Path) -> np.ndarray:
    """Read a colour image as a BGR uint8 array."""
    return _imread(path, cv2.IMREAD_COLOR)


def read_mask(path: Path) -> np.ndarray:
    """Read a single-channel mask as a uint8 array (values are not validated here)."""
    return _imread(path, cv2.IMREAD_GRAYSCALE)


def _imread(path: Path, flags: int) -> np.ndarray:
    if not Path(path).is_file():
        raise FileNotFoundError(f"image not found: {path}")
    image = cv2.imread(str(path), flags)
    if image is None:
        raise ValueError(f"could not decode image: {path}")
    return image


def write_mask(path: Path, mask: np.ndarray) -> None:
    """Write a validated binary mask losslessly as PNG, creating parent directories."""
    path = Path(path)
    if path.suffix.lower() != ".png":
        raise ValueError(f"masks must be saved as PNG to stay lossless, got {path.name}")
    validate_mask(mask, mask.shape[:2], path.name)
    path.parent.mkdir(parents=True, exist_ok=True)
    if not cv2.imwrite(str(path), mask):
        raise OSError(f"could not write mask: {path}")


def save_pair_masks(
    out_dir: Path,
    pair_id: str,
    change_mask: np.ndarray,
    valid_mask: np.ndarray,
    query_shape: tuple[int, ...],
) -> tuple[str, str]:
    """Validate and write both masks for one pair; return their paths relative to ``out_dir``."""
    validate_mask_pair(change_mask, valid_mask, query_shape[:2])
    change_rel = f"{pair_id}/{CHANGE_MASK_FILENAME}"
    valid_rel = f"{pair_id}/{VALID_MASK_FILENAME}"
    write_mask(Path(out_dir) / change_rel, change_mask)
    write_mask(Path(out_dir) / valid_rel, valid_mask)
    return change_rel, valid_rel


def write_results(out_dir: Path, records: list[PairRecord]) -> Path:
    """Write ``results.json`` sorted by pair id and return its path."""
    path = Path(out_dir) / RESULTS_FILENAME
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = [asdict(record) for record in sorted(records, key=lambda record: record.id)]
    path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    return path


def load_results(path: Path) -> tuple[PairRecord, ...]:
    """Read ``results.json`` written by :func:`write_results`."""
    entries = json.loads(Path(path).read_text(encoding="utf-8"))
    return tuple(
        PairRecord(**{**entry, "status": AlignStatus(entry["status"])}) for entry in entries
    )
