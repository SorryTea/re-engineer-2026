"""Evaluation script for physical change detection masks and change decisions.

The module loads image pairs from ``inputs.json`` (using ``DATA_DIR`` from
``roi.io`` by default), locates generated masks in ``outputs/``
(``outputs/<id>/change_mask.png`` and ``outputs/<id>/valid_mask.png``), reads
binary masks for predicted changes, ground-truth changes, and comparability
(``valid_mask``), and evaluates both pixel-level mask accuracy within valid
regions and pair-level change / no-change decisions.

Pipeline overview:
1. Parse ``inputs.json`` (and optional ``ground_truth.json`` / ``results.json``)
   to resolve pair paths, categories, ground-truth change decisions, and
   predicted change decisions.
2. Load grayscale masks and binarize them with threshold greater than 127 into
   ``{0, 1}`` ``uint8`` NumPy arrays, verifying spatial dimensions against
   the corresponding ``query`` image.
3. Compute pixel-level confusion counts (``TP``, ``FP``, ``FN``), coverage
   statistics, and pair-level decision metrics within ``valid_mask == 1``.
4. Aggregate results overall and per category across the dataset.
5. Print per-pair metrics, category breakdown, a JSON summary report, and
   optionally export a Word (``.docx``) or PDF (``.pdf``) evaluation report.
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


def _load_optional_json_map(path: Path | None) -> dict[str, dict]:
    """Wczytuje opcjonalny plik JSON (lista rekordów lub słownik {id: rekord}) i indeksuje po id."""
    if path is None or not path.exists():
        return {}
    with path.open("r", encoding="utf-8") as f:
        data = json.load(f)

    if isinstance(data, dict):
        if "items" in data and isinstance(data["items"], list):
            records = data["items"]
        elif "results" in data and isinstance(data["results"], list):
            records = data["results"]
        else:
            return {str(k): v for k, v in data.items() if isinstance(v, dict)}
    elif isinstance(data, list):
        records = data
    else:
        return {}

    indexed: dict[str, dict] = {}
    for rec in records:
        if isinstance(rec, dict) and "id" in rec:
            indexed[str(rec["id"])] = rec
    return indexed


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
            "category": str(item.get("category") or "uncategorized"),
        }
        if "has_change" in item and item["has_change"] is not None:
            pair["gt_has_change"] = bool(item["has_change"])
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


def _format_pair_files_label(
    pair: dict,
    change_path: Path,
    valid_path: Path,
    pred_path: Path,
) -> str:
    """Buduje czytelny opis plików powiązanych z parą dla raportu."""
    ref_name = Path(pair["reference"]).name
    qry_name = Path(pair["query"]).name
    return (
        f"ref={ref_name}, query={qry_name} | "
        f"pred={pred_path.name} | gt={change_path.name} | valid={valid_path.name}"
    )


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
    *,
    gt_has_change: bool | None = None,
    pred_has_change: bool | None = None,
) -> dict[str, int | float | bool]:
    """Liczy metryki pikselowe w valid_01 == 1 oraz ocenę decyzji zmiana / brak zmiany."""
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

    resolved_gt_change = gt_has_change if gt_has_change is not None else (gt_valid_px > 0)
    resolved_pred_change = pred_has_change if pred_has_change is not None else (pred_valid_px > 0)
    decision_correct = resolved_gt_change == resolved_pred_change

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
        "gt_has_change": bool(resolved_gt_change),
        "pred_has_change": bool(resolved_pred_change),
        "decision_correct": bool(decision_correct),
    }


def _aggregate_group(rows: list[dict]) -> dict[str, int | float]:
    """Agreguje metryki pikselowe i decyzyjne dla zadanej listy wierszy."""
    count = len(rows)
    total_tp = sum(int(r["tp"]) for r in rows)
    total_fp = sum(int(r["fp"]) for r in rows)
    total_fn = sum(int(r["fn"]) for r in rows)
    total_valid_px = sum(int(r["valid_px"]) for r in rows)

    mean_iou = sum(float(r["iou"]) for r in rows) / count if count > 0 else 0.0
    mean_f1 = sum(float(r["f1"]) for r in rows) / count if count > 0 else 0.0

    micro_union = total_tp + total_fp + total_fn
    micro_iou = (total_tp / micro_union) if micro_union > 0 else 1.0

    micro_f1_denom = 2 * total_tp + total_fp + total_fn
    micro_f1 = ((2 * total_tp) / micro_f1_denom) if micro_f1_denom > 0 else 1.0

    dec_tp = sum(1 for r in rows if bool(r["gt_has_change"]) and bool(r["pred_has_change"]))
    dec_fp = sum(1 for r in rows if not bool(r["gt_has_change"]) and bool(r["pred_has_change"]))
    dec_fn = sum(1 for r in rows if bool(r["gt_has_change"]) and not bool(r["pred_has_change"]))
    dec_tn = sum(1 for r in rows if not bool(r["gt_has_change"]) and not bool(r["pred_has_change"]))
    dec_correct = sum(1 for r in rows if bool(r["decision_correct"]))
    decision_accuracy = (dec_correct / count) if count > 0 else 0.0
    dec_f1_denom = 2 * dec_tp + dec_fp + dec_fn
    decision_f1 = ((2 * dec_tp) / dec_f1_denom) if dec_f1_denom > 0 else 1.0

    return {
        "pairs_count": count,
        "mean_iou": float(mean_iou),
        "mean_f1": float(mean_f1),
        "micro_iou": float(micro_iou),
        "micro_f1": float(micro_f1),
        "total_tp": total_tp,
        "total_fp": total_fp,
        "total_fn": total_fn,
        "total_valid_px": total_valid_px,
        "decision_accuracy": float(decision_accuracy),
        "decision_f1": float(decision_f1),
        "decision_tp": dec_tp,
        "decision_fp": dec_fp,
        "decision_fn": dec_fn,
        "decision_tn": dec_tn,
    }


def evaluate_dataset(
    pairs: list[dict],
    gt_dir: Path | None = None,
    pred_dir: Path | None = None,
    ground_truth_json: Path | None = None,
    results_json: Path | None = None,
) -> tuple[list[dict], dict[str, object]]:
    per_pair_results: list[dict] = []
    pred_root = pred_dir if pred_dir is not None else Path("outputs")

    gt_records = _load_optional_json_map(ground_truth_json)
    res_records = _load_optional_json_map(
        results_json if results_json is not None else (pred_root / "results.json")
    )

    for pair in pairs:
        pair_id = str(pair["id"])
        query_img = cv2.imread(str(pair["query"]), cv2.IMREAD_GRAYSCALE)
        if query_img is None:
            raise FileNotFoundError(f"Nie można odczytać query: {pair['query']}")
        expected_shape = query_img.shape[:2]

        change_path, valid_path, pred_path = resolve_pair_mask_paths(pair, gt_dir, pred_dir)

        gt_change_01 = load_binary_mask_01(change_path, expected_shape)
        valid_01 = load_binary_mask_01(valid_path, expected_shape)
        pred_01 = load_binary_mask_01(pred_path, expected_shape)

        gt_rec = gt_records.get(pair_id, {})
        res_rec = res_records.get(pair_id, {})

        category = str(
            gt_rec.get("category")
            or res_rec.get("category")
            or pair.get("category")
            or "uncategorized"
        )
        gt_has_change = (
            bool(gt_rec["has_change"])
            if "has_change" in gt_rec and gt_rec["has_change"] is not None
            else pair.get("gt_has_change")
        )
        pred_has_change = (
            bool(res_rec["has_change"])
            if "has_change" in res_rec and res_rec["has_change"] is not None
            else None
        )

        metrics = compute_pair_metrics(
            pred_01,
            gt_change_01,
            valid_01,
            gt_has_change=gt_has_change,
            pred_has_change=pred_has_change,
        )
        row = {
            "id": pair_id,
            "category": category,
            "files": _format_pair_files_label(pair, change_path, valid_path, pred_path),
            **metrics,
        }
        per_pair_results.append(row)

    summary: dict[str, object] = _aggregate_group(per_pair_results)

    categories = sorted({str(r["category"]) for r in per_pair_results})
    by_category: dict[str, dict[str, int | float]] = {
        cat: _aggregate_group([r for r in per_pair_results if str(r["category"]) == cat])
        for cat in categories
    }
    summary["by_category"] = by_category
    return per_pair_results, summary


def write_docx_report(
    output_path: Path,
    per_pair: list[dict],
    summary: dict[str, object],
    inputs_path: Path,
    pred_dir: Path,
) -> None:
    """Generuje raport ewaluacyjny w formacie Word (.docx)."""
    try:
        from docx import Document
    except ImportError as exc:
        raise RuntimeError(
            "Brak biblioteki 'python-docx'. Zainstaluj ją komendą: uv add python-docx"
        ) from exc

    doc = Document()
    doc.add_heading("Raport ewaluacji detekcji zmian na płytce PCB", level=1)
    doc.add_paragraph(f"Źródło danych: {inputs_path}")
    doc.add_paragraph(f"Katalog predykcji: {pred_dir}")

    doc.add_heading("Podsumowanie ogólne (wszystkie ocenione pary)", level=2)
    summary_table = doc.add_table(rows=1, cols=2)
    summary_table.style = "Light Grid Accent 1"
    hdr_cells = summary_table.rows[0].cells
    hdr_cells[0].text = "Metryka zbiorcza"
    hdr_cells[1].text = "Wartość"

    summary_rows = [
        ("Liczba par (pairs_count)", str(summary["pairs_count"])),
        ("Średnie IoU (mean_iou)", f"{float(summary['mean_iou']):.4f}"),
        ("Średnie F1 (mean_f1)", f"{float(summary['mean_f1']):.4f}"),
        ("Micro IoU (micro_iou)", f"{float(summary['micro_iou']):.4f}"),
        ("Micro F1 (micro_f1)", f"{float(summary['micro_f1']):.4f}"),
        ("Trafność decyzji (decision_accuracy)", f"{float(summary['decision_accuracy']):.4f}"),
        ("Decyzje F1 (decision_f1)", f"{float(summary['decision_f1']):.4f}"),
        (
            "Decyzje TP / FP / FN / TN",
            f"{summary['decision_tp']} / {summary['decision_fp']} / "
            f"{summary['decision_fn']} / {summary['decision_tn']}",
        ),
        ("Suma TP (total_tp)", str(summary["total_tp"])),
        ("Suma FP (total_fp)", str(summary["total_fp"])),
        ("Suma FN (total_fn)", str(summary["total_fn"])),
        ("Suma pikseli valid (total_valid_px)", str(summary["total_valid_px"])),
    ]
    for label, val in summary_rows:
        row_cells = summary_table.add_row().cells
        row_cells[0].text = label
        row_cells[1].text = val

    by_category = summary.get("by_category")
    if isinstance(by_category, dict) and by_category:
        doc.add_heading("Podsumowanie według kategorii", level=2)
        cat_headers = [
            "Kategoria",
            "Liczba par",
            "Mean IoU",
            "Mean F1",
            "Dec. Acc.",
            "Dec. F1",
            "FP pikseli",
            "FN pikseli",
        ]
        cat_table = doc.add_table(rows=1, cols=len(cat_headers))
        cat_table.style = "Light Grid Accent 1"
        for idx, title in enumerate(cat_headers):
            cat_table.rows[0].cells[idx].text = title

        for cat_name, cat_stats in by_category.items():
            cells = cat_table.add_row().cells
            cells[0].text = str(cat_name)
            cells[1].text = str(cat_stats["pairs_count"])
            cells[2].text = f"{float(cat_stats['mean_iou']):.4f}"
            cells[3].text = f"{float(cat_stats['mean_f1']):.4f}"
            cells[4].text = f"{float(cat_stats['decision_accuracy']):.4f}"
            cells[5].text = f"{float(cat_stats['decision_f1']):.4f}"
            cells[6].text = str(cat_stats["total_fp"])
            cells[7].text = str(cat_stats["total_fn"])

    doc.add_heading("Wyniki dla poszczególnych par / plików", level=2)
    headers = [
        "ID",
        "Kategoria",
        "Pliki",
        "Decyzja (GT/Pred)",
        "IoU",
        "F1",
        "TP",
        "FP",
        "FN",
        "valid_px",
    ]
    pairs_table = doc.add_table(rows=1, cols=len(headers))
    pairs_table.style = "Light Grid Accent 1"
    for idx, title in enumerate(headers):
        pairs_table.rows[0].cells[idx].text = title

    for row in per_pair:
        cells = pairs_table.add_row().cells
        cells[0].text = str(row["id"])
        cells[1].text = str(row.get("category", "uncategorized"))
        cells[2].text = str(row.get("files", ""))
        cells[3].text = f"{int(bool(row['gt_has_change']))}/{int(bool(row['pred_has_change']))}"
        cells[4].text = f"{float(row['iou']):.4f}"
        cells[5].text = f"{float(row['f1']):.4f}"
        cells[6].text = str(row["tp"])
        cells[7].text = str(row["fp"])
        cells[8].text = str(row["fn"])
        cells[9].text = str(row["valid_px"])

    output_path.parent.mkdir(parents=True, exist_ok=True)
    doc.save(str(output_path))


def write_pdf_report(
    output_path: Path,
    per_pair: list[dict],
    summary: dict[str, object],
    inputs_path: Path,
    pred_dir: Path,
) -> None:
    """Generuje raport ewaluacyjny w formacie PDF (wymaga reportlab)."""
    try:
        from reportlab.lib import colors
        from reportlab.lib.pagesizes import A4, landscape
        from reportlab.lib.styles import getSampleStyleSheet
        from reportlab.platypus import Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle
    except ImportError as exc:
        raise RuntimeError(
            "Brak biblioteki 'reportlab'. Zainstaluj ją komendą: uv add reportlab"
        ) from exc

    output_path.parent.mkdir(parents=True, exist_ok=True)
    doc = SimpleDocTemplate(str(output_path), pagesize=landscape(A4))
    styles = getSampleStyleSheet()
    story = [
        Paragraph("Raport ewaluacji detekcji zmian na płytce PCB", styles["Title"]),
        Spacer(1, 8),
        Paragraph(f"Źródło danych: {inputs_path}", styles["Normal"]),
        Paragraph(f"Katalog predykcji: {pred_dir}", styles["Normal"]),
        Spacer(1, 12),
        Paragraph("Podsumowanie ogólne (wszystkie ocenione pary)", styles["Heading2"]),
        Spacer(1, 6),
    ]

    summary_data = [
        [
            "pairs_count",
            "mean_iou",
            "mean_f1",
            "micro_iou",
            "micro_f1",
            "dec_acc",
            "dec_f1",
            "TP",
            "FP",
            "FN",
        ],
        [
            str(summary["pairs_count"]),
            f"{float(summary['mean_iou']):.4f}",
            f"{float(summary['mean_f1']):.4f}",
            f"{float(summary['micro_iou']):.4f}",
            f"{float(summary['micro_f1']):.4f}",
            f"{float(summary['decision_accuracy']):.4f}",
            f"{float(summary['decision_f1']):.4f}",
            str(summary["total_tp"]),
            str(summary["total_fp"]),
            str(summary["total_fn"]),
        ],
    ]
    summary_tbl = Table(summary_data, repeatRows=1)
    summary_tbl.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#1F4E78")),
                ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
                ("GRID", (0, 0), (-1, -1), 0.5, colors.grey),
                ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
                ("FONTSIZE", (0, 0), (-1, -1), 8),
            ]
        )
    )
    story.append(summary_tbl)

    by_category = summary.get("by_category")
    if isinstance(by_category, dict) and by_category:
        story.append(Spacer(1, 12))
        story.append(Paragraph("Podsumowanie według kategorii", styles["Heading2"]))
        story.append(Spacer(1, 6))
        cat_data = [
            ["Kategoria", "Liczba par", "Mean IoU", "Mean F1", "Dec. Acc.", "Dec. F1", "FP", "FN"]
        ]
        for cat_name, cat_stats in by_category.items():
            cat_data.append(
                [
                    str(cat_name),
                    str(cat_stats["pairs_count"]),
                    f"{float(cat_stats['mean_iou']):.4f}",
                    f"{float(cat_stats['mean_f1']):.4f}",
                    f"{float(cat_stats['decision_accuracy']):.4f}",
                    f"{float(cat_stats['decision_f1']):.4f}",
                    str(cat_stats["total_fp"]),
                    str(cat_stats["total_fn"]),
                ]
            )
        cat_tbl = Table(cat_data, repeatRows=1)
        cat_tbl.setStyle(
            TableStyle(
                [
                    ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#2F5597")),
                    ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
                    ("GRID", (0, 0), (-1, -1), 0.5, colors.grey),
                    ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
                    ("FONTSIZE", (0, 0), (-1, -1), 7.5),
                ]
            )
        )
        story.append(cat_tbl)

    story.append(Spacer(1, 14))
    story.append(Paragraph("Wyniki dla poszczególnych par / plików", styles["Heading2"]))
    story.append(Spacer(1, 6))

    table_rows = [
        [
            "ID",
            "Kategoria",
            "Pliki",
            "Dec GT/Pred",
            "IoU",
            "F1",
            "TP",
            "FP",
            "FN",
            "valid_px",
        ]
    ]
    for row in per_pair:
        table_rows.append(
            [
                str(row["id"]),
                str(row.get("category", "uncategorized")),
                str(row.get("files", "")),
                f"{int(bool(row['gt_has_change']))}/{int(bool(row['pred_has_change']))}",
                f"{float(row['iou']):.4f}",
                f"{float(row['f1']):.4f}",
                str(row["tp"]),
                str(row["fp"]),
                str(row["fn"]),
                str(row["valid_px"]),
            ]
        )

    pairs_tbl = Table(table_rows, repeatRows=1)
    pairs_tbl.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#2F5597")),
                ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
                ("GRID", (0, 0), (-1, -1), 0.5, colors.grey),
                ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
                ("FONTSIZE", (0, 0), (-1, -1), 7.5),
            ]
        )
    )
    story.append(pairs_tbl)
    doc.build(story)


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
        "--ground-truth-json",
        type=Path,
        default=None,
        help="Plik ground_truth.json z has_change / category (domyślnie obok inputs.json).",
    )
    parser.add_argument(
        "--results-json",
        type=Path,
        default=None,
        help="Opcjonalny plik results.json z has_change dla par (domyślnie <out>/results.json).",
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
    parser.add_argument(
        "--report-docx",
        type=Path,
        default=None,
        help="Opcjonalna ścieżka wyjściowa raportu Word (.docx)",
    )
    parser.add_argument(
        "--report-pdf",
        type=Path,
        default=None,
        help="Opcjonalna ścieżka wyjściowa raportu PDF (.pdf)",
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
    per_pair, summary = evaluate_dataset(
        selected_pairs,
        gt_dir=args.gt_dir,
        pred_dir=args.pred_dir,
        ground_truth_json=args.ground_truth_json or args.inputs.parent / "ground_truth.json",
        results_json=args.results_json,
    )

    for row in per_pair:
        print(
            f"{row['id']} [{row['category']}]: IoU={row['iou']:.4f}, F1={row['f1']:.4f}, "
            f"dec={int(bool(row['gt_has_change']))}->{int(bool(row['pred_has_change']))} "
            f"({'OK' if row['decision_correct'] else 'ERR'}), "
            f"TP={row['tp']}, FP={row['fp']}, FN={row['fn']}, valid_px={row['valid_px']}"
        )

    print("\nPodsumowanie zbiorcze:")
    print(json.dumps(summary, indent=2, ensure_ascii=False))

    if args.report_docx is not None:
        write_docx_report(
            output_path=args.report_docx,
            per_pair=per_pair,
            summary=summary,
            inputs_path=args.inputs,
            pred_dir=args.pred_dir,
        )
        print(f"Zapisano raport DOCX: {args.report_docx}")

    if args.report_pdf is not None:
        write_pdf_report(
            output_path=args.report_pdf,
            per_pair=per_pair,
            summary=summary,
            inputs_path=args.inputs,
            pred_dir=args.pred_dir,
        )
        print(f"Zapisano raport PDF: {args.report_pdf}")
