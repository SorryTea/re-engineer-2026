"""Evaluation script for physical change detection masks.

The module loads image pairs from ``inputs.json`` (using ``DATA_DIR`` from
``roi.io`` by default), locates generated masks in ``outputs/``
(``outputs/<id>/change_mask.png`` and ``outputs/<id>/valid_mask.png``), reads
binary masks for predicted changes, ground-truth changes, and comparability
(``valid_mask``, where active pixels mark comparable regions and zero pixels mark
excluded areas), and evaluates detection quality strictly within valid regions.

Pipeline overview:
1. Parse ``inputs.json`` and resolve pair paths (``id``, ``reference``,
   ``query``, and optional mask paths), selecting pairs available in ``outputs/``
   or passed via ``--ids``.
2. Load grayscale masks and binarize them with threshold greater than 127 into
   ``{0, 1}`` ``uint8`` NumPy arrays, verifying spatial dimensions against
   the corresponding ``query`` image.
3. Compute pixel-level confusion counts (``TP``, ``FP``, ``FN``) and
   coverage statistics (``valid_px``, ``gt_valid_px``, ``pred_valid_px``)
   restricted to ``valid_mask == 1``.
4. Calculate per-pair metrics (``IoU``, ``F1``, ``Precision``, ``Recall``)
   and aggregate results across the dataset using both pair-level averages
   (``mean_iou``, ``mean_f1``) and pooled pixel counts (``micro_iou``,
   ``micro_f1``, ``total_tp``, ``total_fp``, ``total_fn``).
5. Print per-pair metrics and a JSON summary report to standard output.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import numpy as np

try:
    from roi.io import DATA_DIR as DEFAULT_DATA_DIR
except ImportError:
    DEFAULT_DATA_DIR = Path("REalityOrIlusion")


def load_pairs(inputs_path: Path) -> list[dict]:
    base_dir = inputs_path.parent
    with inputs_path.open("r", encoding="utf-8") as f:
        raw_pairs = json.load(f)

    pairs: list[dict] = []
    for item in raw_pairs:
        pair: dict = {
            "id": item["id"],
            "reference": base_dir / item["reference"],
            "query": base_dir / item["query"],
        }
        for key in ("change_mask", "valid_mask", "pred_mask"):
            if key in item and item[key] is not None:
                pair[key] = base_dir / item[key]
        pairs.append(pair)
    return pairs


def load_binary_mask_01(path: Path, expected_shape: tuple[int, int] | None = None) -> np.ndarray:
    """Wczytuje maskę w skali szarości i zwraca tablicę uint8 z wartościami {0, 1}."""
    mask = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    if mask is None:
        raise FileNotFoundError(f"Nie można odczytać maski: {path}")

    if expected_shape is not None and mask.shape[:2] != expected_shape:
        raise ValueError(
            f"Niezgodny kształt maski {path}: otrzymano {mask.shape[:2]}, "
            f"oczekiwano {expected_shape}"
        )

    return (mask > 127).astype(np.uint8)


def _infer_dataset_root(query_path: Path) -> Path:
    """Wyznacza katalog główny datasetu dla ścieżki typu .../pairs/<id>/query.jpg."""
    if query_path.parent.parent.name == "pairs":
        return query_path.parent.parent.parent
    return query_path.parent.parent


def find_pred_mask_path(pair_id: str, pred_root: Path, pair: dict | None = None) -> Path:
    """Znajduje plik maski zmian dla danego ID w katalogu outputs."""
    if pair and "pred_mask" in pair:
        return pair["pred_mask"]

    candidates = [
        pred_root / pair_id / "change_mask.png",
        pred_root / f"{pair_id}_change.png",
        pred_root / f"{pair_id}.png",
    ]
    return next((candidate for candidate in candidates if candidate.exists()), candidates[0])


def resolve_pair_mask_paths(
    pair: dict,
    gt_dir: Path | None,
    pred_dir: Path | None,
) -> tuple[Path, Path, Path]:
    """Wyznacza ścieżki do change_mask (GT), valid_mask oraz pred_mask z outputs."""
    pair_id = pair["id"]
    dataset_root = _infer_dataset_root(pair["query"])

    if gt_dir is not None:
        gt_root = gt_dir
    elif (dataset_root / "ground_truth").exists():
        gt_root = dataset_root / "ground_truth"
    else:
        gt_root = dataset_root

    pred_root = pred_dir if pred_dir is not None else Path("outputs")

    change_path = pair.get("change_mask") or (gt_root / pair_id / "change_mask.png")

    if "valid_mask" in pair:
        valid_path = pair["valid_mask"]
    else:
        gt_valid_candidate = gt_root / pair_id / "valid_mask.png"
        out_valid_candidate = pred_root / pair_id / "valid_mask.png"
        if gt_valid_candidate.exists():
            valid_path = gt_valid_candidate
        elif out_valid_candidate.exists():
            valid_path = out_valid_candidate
        else:
            valid_path = gt_valid_candidate

    pred_path = find_pred_mask_path(pair_id, pred_root, pair)
    return change_path, valid_path, pred_path


def iter_output_pairs(
    pairs: list[dict],
    pred_dir: Path | None,
    ids: list[str] | None = None,
    strict_missing: bool = False,
) -> list[dict]:
    """Zwraca pary w kolejności występowania masek w katalogu outputs."""
    pred_root = pred_dir if pred_dir is not None else Path("outputs")
    by_id = {pair["id"]: pair for pair in pairs}

    if ids:
        ordered_ids = ids
    else:
        ordered_ids = []
        if pred_root.exists():
            for sub in sorted(pred_root.iterdir(), key=lambda p: p.name.lower()):
                if sub.is_dir() and (sub / "change_mask.png").exists() and sub.name in by_id:
                    ordered_ids.append(sub.name)
            if not ordered_ids:
                for png in sorted(pred_root.glob("*.png"), key=lambda p: p.name.lower()):
                    stem = png.stem
                    matched_id = stem[:-7] if stem.endswith("_change") else stem
                    if matched_id in by_id and matched_id not in ordered_ids:
                        ordered_ids.append(matched_id)

        # Jeśli w outputs nie znaleziono nic po skanowaniu, użyj wszystkich par z inputs.json
        if not ordered_ids and not strict_missing:
            ordered_ids = [pair["id"] for pair in pairs]

    selected: list[dict] = []
    for pair_id in ordered_ids:
        if pair_id not in by_id:
            raise KeyError(f"Nie znaleziono id '{pair_id}' w pliku inputs.json")
        pair = by_id[pair_id]
        pred_path = find_pred_mask_path(pair_id, pred_root, pair)
        if strict_missing and not pred_path.exists():
            raise FileNotFoundError(f"Brak maski predykcji dla {pair_id}: {pred_path}")
        if pred_path.exists() or strict_missing:
            selected.append(pair)
    return selected


def compute_pair_metrics(
    pred_01: np.ndarray,
    gt_change_01: np.ndarray,
    valid_01: np.ndarray,
) -> dict[str, int | float]:
    """Liczy TP, FP, FN, IoU, F1, Precision i Recall wyłącznie w obszarze valid_01 == 1."""
    if not (pred_01.shape == gt_change_01.shape == valid_01.shape):
        raise ValueError(
            f"Niezgodne wymiary masek: pred={pred_01.shape}, "
            f"gt={gt_change_01.shape}, valid={valid_01.shape}"
        )

    pred = pred_01 > 0
    gt = gt_change_01 > 0
    valid = valid_01 > 0

    tp = int((pred & gt & valid).sum())
    fp = int((pred & ~gt & valid).sum())
    fn = int((~pred & gt & valid).sum())

    valid_px = int(valid.sum())
    gt_valid_px = int((gt & valid).sum())
    pred_valid_px = int((pred & valid).sum())

    union = tp + fp + fn
    iou = (tp / union) if union > 0 else 1.0

    f1_denom = 2 * tp + fp + fn
    f1 = ((2 * tp) / f1_denom) if f1_denom > 0 else 1.0

    precision = (tp / (tp + fp)) if (tp + fp) > 0 else (1.0 if fn == 0 else 0.0)
    recall = (tp / (tp + fn)) if (tp + fn) > 0 else (1.0 if fp == 0 else 0.0)

    return {
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "iou": float(iou),
        "f1": float(f1),
        "precision": float(precision),
        "recall": float(recall),
        "valid_px": valid_px,
        "gt_valid_px": gt_valid_px,
        "pred_valid_px": pred_valid_px,
    }


def evaluate_dataset(
    pairs: list[dict],
    gt_dir: Path | None = None,
    pred_dir: Path | None = None,
) -> tuple[list[dict], dict[str, int | float]]:
    per_pair_results: list[dict] = []

    total_tp = 0
    total_fp = 0
    total_fn = 0
    total_valid_px = 0

    for pair in pairs:
        query_img = cv2.imread(str(pair["query"]), cv2.IMREAD_GRAYSCALE)
        if query_img is None:
            raise FileNotFoundError(f"Nie można odczytać query: {pair['query']}")
        expected_shape = query_img.shape[:2]

        change_path, valid_path, pred_path = resolve_pair_mask_paths(pair, gt_dir, pred_dir)

        gt_change_01 = load_binary_mask_01(change_path, expected_shape)
        valid_01 = load_binary_mask_01(valid_path, expected_shape)
        pred_01 = load_binary_mask_01(pred_path, expected_shape)

        metrics = compute_pair_metrics(pred_01, gt_change_01, valid_01)
        row = {"id": pair["id"], **metrics}
        per_pair_results.append(row)

        total_tp += int(metrics["tp"])
        total_fp += int(metrics["fp"])
        total_fn += int(metrics["fn"])
        total_valid_px += int(metrics["valid_px"])

    count = len(per_pair_results)
    mean_iou = sum(float(r["iou"]) for r in per_pair_results) / count if count > 0 else 0.0
    mean_f1 = sum(float(r["f1"]) for r in per_pair_results) / count if count > 0 else 0.0

    micro_union = total_tp + total_fp + total_fn
    micro_iou = (total_tp / micro_union) if micro_union > 0 else 1.0

    micro_f1_denom = 2 * total_tp + total_fp + total_fn
    micro_f1 = ((2 * total_tp) / micro_f1_denom) if micro_f1_denom > 0 else 1.0

    summary: dict[str, int | float] = {
        "pairs_count": count,
        "mean_iou": float(mean_iou),
        "mean_f1": float(mean_f1),
        "micro_iou": float(micro_iou),
        "micro_f1": float(micro_f1),
        "total_tp": total_tp,
        "total_fp": total_fp,
        "total_fn": total_fn,
        "total_valid_px": total_valid_px,
    }
    return per_pair_results, summary


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Ewaluacja masek zmian w obrębie obszaru porównywalnego (valid_mask)."
    )
    parser.add_argument(
        "--inputs",
        type=Path,
        default=DEFAULT_DATA_DIR / "inputs.json",
        help="Ścieżka do pliku inputs.json (domyślnie DATA_DIR / inputs.json)",
    )
    parser.add_argument(
        "--gt-dir",
        type=Path,
        default=None,
        help=(
            "Opcjonalny katalog ground_truth "
            "(<gt-dir>/<id>/change_mask.png, <gt-dir>/<id>/valid_mask.png)"
        ),
    )
    parser.add_argument(
        "--out",
        "--pred-dir",
        dest="pred_dir",
        type=Path,
        default=Path("outputs"),
        help="Katalog z wynikami z potoku (<out>/<id>/change_mask.png)",
    )
    parser.add_argument(
        "--ids",
        nargs="*",
        default=None,
        help="Opcjonalna lista identyfikatorów par do oceny (np. roi_p_001 roi_p_005)",
    )
    parser.add_argument(
        "--strict-missing",
        action="store_true",
        help="Zgłoś błąd, jeśli dla wybranego ID brakuje maski w katalogu wyjściowym.",
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    all_pairs = load_pairs(args.inputs)
    selected_pairs = iter_output_pairs(
        all_pairs,
        pred_dir=args.pred_dir,
        ids=args.ids,
        strict_missing=args.strict_missing,
    )
    per_pair, summary = evaluate_dataset(selected_pairs, gt_dir=args.gt_dir, pred_dir=args.pred_dir)

    for row in per_pair:
        print(
            f"{row['id']}: IoU={row['iou']:.4f}, F1={row['f1']:.4f}, "
            f"TP={row['tp']}, FP={row['fp']}, FN={row['fn']}, valid_px={row['valid_px']}"
        )

    print("\nPodsumowanie zbiorcze:")
    print(json.dumps(summary, indent=2, ensure_ascii=False))
