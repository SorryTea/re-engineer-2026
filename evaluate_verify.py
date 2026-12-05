"""Offline evaluator for verifier.json diagnostics against ground_truth.json.

Two separate analyses. Neither reruns alignment or inference; both read a
cached ``verifier.json`` plus ``ground_truth.json``.

**1. Veto-only comparison (production-relevant).** For each pair, start from
the baseline OpenCV decision stored in the cache. Preserve ``no_defect``,
``uncertain`` and ``failed`` outcomes exactly. For a baseline-positive
``defect`` pair, identify the *decision-driving candidate* — the largest
retained connected component, i.e. ``candidates[0]`` in the verifier output,
which is what the detector's ``top_area``/``top_peak`` checks already used.
Report its similarity and whether a veto at each tested cutoff
(``similarity >= cutoff`` ⇒ flip to ``no_defect``) would change the pair-level
answer. Fields that cannot be reconstructed from the cache (missing
``decision``, no candidates, or ``similarity is None``) are reported literally
rather than approximated.

**2. Exploratory cutoff sweep.** The earlier "defect iff at least one
candidate has similarity < cutoff" summary, kept for comparison with the
decoupled filter work. **Exploratory only** — does not match the real
detector decision rule and must not be used to tune a production threshold.

Candidate↔GT overlap uses the candidate's padded bbox against the GT change
mask inside the GT comparable area. **Padded-bbox overlap is approximate**:
the bbox may extend past the actual component outline. Ground truth is never
used in the prediction path.

Example::

    uv run --locked python evaluate_verify.py \\
        --verifier verifier.json \\
        --ground-truth REalityOrIlusion/ground_truth.json \\
        --veto-cutoffs 0.70 0.80 0.85 0.90
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np


def _overlap(mask: np.ndarray | None, bbox: tuple[int, int, int, int]) -> int:
    """Number of pixels inside ``bbox`` where ``mask > 127``; 0 if mask is None."""
    if mask is None:
        return 0
    x, y, w, h = bbox
    patch = mask[y : y + h, x : x + w]
    if patch.size == 0:
        return 0
    return int((patch > 127).sum())


def _load_gt_defect(gt_entry: dict | None, gt_root: Path) -> np.ndarray | None:
    """Return the per-pair GT defect mask, or None when no defect is annotated."""
    if gt_entry is None or not gt_entry.get("has_change"):
        return None
    gc = cv2.imread(str(gt_root / gt_entry["change_mask"]), cv2.IMREAD_GRAYSCALE)
    gv = cv2.imread(str(gt_root / gt_entry["valid_mask"]), cv2.IMREAD_GRAYSCALE)
    if gc is None or gv is None:
        return None
    return ((gc > 127) & (gv > 127)).astype(np.uint8) * 255


def _driver(pair: dict) -> tuple[dict | None, str | None]:
    """Return ``(driving_candidate, reason_missing)`` for a baseline-positive pair.

    The decision-driving candidate is the largest retained component — in
    verifier.json the candidates are sorted by area descending, so this is
    ``candidates[0]``. If the candidate list is empty or missing (e.g. the
    cache lacks the required fields), returns ``(None, reason)`` so the caller
    can surface the missing field instead of fabricating a decision.
    """
    cands = pair.get("candidates")
    if cands is None:
        return None, "candidates-field-missing"
    if not cands:
        return None, "no-candidates-cached"
    return cands[0], None


def _veto_label(sim: float | None, cutoff: float) -> str:
    """Decision change at ``cutoff``: 'flip' (would remove the defect), 'keep', 'n/a'."""
    if sim is None:
        return "n/a"
    return "flip" if sim >= cutoff else "keep"


def is_veto_eligible(pair: dict) -> bool:
    """Only OK-aligned, baseline-``defect`` pairs are eligible for veto.

    Uncertain or failed alignments are counted separately in the summary and
    must display ``n/a`` in every veto column of the per-pair table. Shared
    predicate so both views cannot drift.
    """
    return pair.get("align_status") == "ok" and pair.get("decision") == "defect"


def _veto_table(pairs: list[dict], gt_root: Path, gt_entries: dict, cutoffs: list[float]) -> None:
    """Print the one-row-per-pair veto-only comparison table."""
    header = (
        f"{'id':10s} {'align':9s} {'baseline':10s} "
        f"{'drive_a':>8s} {'drive_pk':>8s} {'drive_cov':>9s} {'drive_sim':>10s} "
        f"{'hits_def':>8s} "
    )
    header += " ".join(f"veto@{c:4.2f}" for c in cutoffs)
    print(header)
    for pair in pairs:
        pid = pair["id"]
        align_status = pair.get("align_status", "?")
        baseline = pair.get("decision", "missing")
        gt_mask = _load_gt_defect(gt_entries.get(pid), gt_root)

        # Veto is only applicable when alignment is OK and baseline is defect.
        # For every other case (no_defect baseline, or uncertain / failed
        # alignment) the summary counts the pair separately; keep the per-pair
        # columns consistent by showing n/a in every veto column. Alignment
        # status and baseline decision stay visible as their own fields.
        if not is_veto_eligible(pair):
            row = (
                f"{pid:10s} {align_status:9s} {baseline:10s} "
                f"{'-':>8s} {'-':>8s} {'-':>9s} {'-':>10s} {'-':>8s} "
                + " ".join(f"{'n/a':>9s}" for _ in cutoffs)
            )
            print(row)
            continue

        drive, missing = _driver(pair)
        if drive is None:
            row = (
                f"{pid:10s} {align_status:9s} {baseline:10s} "
                f"{missing:>8s} {missing:>8s} {missing:>9s} {missing:>10s} {'-':>8s} "
                + " ".join(f"{'n/a':>9s}" for _ in cutoffs)
            )
            print(row)
            continue

        hit = _overlap(gt_mask, tuple(drive["bbox"])) > 0
        sim = drive.get("similarity")
        sim_s = f"{sim:.3f}" if isinstance(sim, (int, float)) else "missing"
        peak = drive.get("peak")
        peak_s = f"{peak:>8d}" if isinstance(peak, int) else f"{'missing':>8s}"
        area = drive.get("area")
        area_s = f"{area:>8d}" if isinstance(area, int) else f"{'missing':>8s}"
        cov = drive.get("coverage")
        cov_s = f"{cov:>9.3f}" if isinstance(cov, (int, float)) else f"{'missing':>9s}"
        row = (
            f"{pid:10s} {align_status:9s} {baseline:10s} "
            f"{area_s} {peak_s} {cov_s} {sim_s:>10s} "
            f"{('T' if hit else 'F'):>8s} "
            + " ".join(f"{_veto_label(sim, c):>9s}" for c in cutoffs)
        )
        print(row)


def _veto_summary(pairs: list[dict], gt_root: Path, gt_entries: dict, cutoffs: list[float]) -> None:
    """Pair-level before/after counts per veto cutoff (padded-bbox overlap approximate)."""
    print(
        f"\n{'cutoff':>6s} {'FP':>4s} {'TN':>4s} {'TP':>4s} {'FN':>4s} {'uncertain':>9s} "
        f"{'drive_lost':>18s}"
    )
    baseline_counts = {"FP": 0, "TN": 0, "TP": 0, "FN": 0, "unc": 0}
    for pair in pairs:
        align_status = pair.get("align_status", "?")
        baseline = pair.get("decision", "missing")
        gt_entry = gt_entries.get(pair["id"])
        gt = bool(gt_entry.get("has_change")) if gt_entry else False
        if align_status != "ok":
            baseline_counts["unc"] += 1
            continue
        if is_veto_eligible(pair) and gt:
            baseline_counts["TP"] += 1
        elif is_veto_eligible(pair) and not gt:
            baseline_counts["FP"] += 1
        elif baseline == "no_defect" and gt:
            baseline_counts["FN"] += 1
        else:
            baseline_counts["TN"] += 1
    print(
        f"{'baseline':>6s} {baseline_counts['FP']:4d} {baseline_counts['TN']:4d} "
        f"{baseline_counts['TP']:4d} {baseline_counts['FN']:4d} "
        f"{baseline_counts['unc']:9d} {'-':>18s}"
    )
    for cutoff in cutoffs:
        counts = {"FP": 0, "TN": 0, "TP": 0, "FN": 0, "unc": 0}
        lost = []
        for pair in pairs:
            align_status = pair.get("align_status", "?")
            baseline = pair.get("decision", "missing")
            gt_entry = gt_entries.get(pair["id"])
            gt = bool(gt_entry.get("has_change")) if gt_entry else False
            if align_status != "ok":
                counts["unc"] += 1
                continue
            if not is_veto_eligible(pair):
                if baseline == "no_defect" and gt:
                    counts["FN"] += 1
                else:
                    counts["TN"] += 1
                continue
            drive, _ = _driver(pair)
            vetoed = False
            if drive is not None:
                sim = drive.get("similarity")
                if isinstance(sim, (int, float)) and sim >= cutoff:
                    vetoed = True
                    gt_mask = _load_gt_defect(gt_entry, gt_root)
                    if gt and _overlap(gt_mask, tuple(drive["bbox"])) > 0:
                        lost.append(pair["id"])
            if vetoed:
                if gt:
                    counts["FN"] += 1
                else:
                    counts["TN"] += 1
            else:
                if gt:
                    counts["TP"] += 1
                else:
                    counts["FP"] += 1
        print(
            f"{cutoff:6.2f} {counts['FP']:4d} {counts['TN']:4d} "
            f"{counts['TP']:4d} {counts['FN']:4d} "
            f"{counts['unc']:9d} {(','.join(lost) if lost else '-'):>18s}"
        )


def _exploratory_sweep(pairs: list[dict], gt_entries: dict, cutoffs: list[float]) -> None:
    """The older 'any candidate < cutoff' rule. EXPLORATORY ONLY."""
    print("\nEXPLORATORY ONLY (does NOT match the OpenCV decision rule; do not tune on this):")
    print(f"{'cutoff':>6s} {'FP':>4s} {'TN':>4s} {'TP':>4s} {'FN':>4s}")
    for cutoff in cutoffs:
        counts = {"TP": 0, "TN": 0, "FP": 0, "FN": 0}
        for pair in pairs:
            if pair.get("align_status") != "ok":
                continue
            cands = pair.get("candidates", [])
            pred = any(
                isinstance(c.get("similarity"), (int, float)) and c["similarity"] < cutoff
                for c in cands
            )
            gt_entry = gt_entries.get(pair["id"])
            gt = bool(gt_entry.get("has_change")) if gt_entry else False
            if gt and pred:
                counts["TP"] += 1
            elif gt and not pred:
                counts["FN"] += 1
            elif pred and not gt:
                counts["FP"] += 1
            else:
                counts["TN"] += 1
        print(
            f"{cutoff:6.2f} {counts['FP']:4d} {counts['TN']:4d} {counts['TP']:4d} {counts['FN']:4d}"
        )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--verifier", required=True, type=Path)
    parser.add_argument("--ground-truth", required=True, type=Path)
    parser.add_argument(
        "--veto-cutoffs",
        nargs="*",
        type=float,
        default=[0.70, 0.80, 0.85, 0.90],
        help="veto cutoffs for the production-relevant comparison",
    )
    parser.add_argument(
        "--sweep-cutoffs",
        nargs="*",
        type=float,
        default=[0.50, 0.60, 0.70, 0.80, 0.90],
        help="cutoffs for the exploratory 'any candidate < cutoff' sweep",
    )
    args = parser.parse_args(argv)

    data = json.loads(args.verifier.read_text())
    gt_entries = {g["id"]: g for g in json.loads(args.ground_truth.read_text())}
    gt_root = args.ground_truth.parent
    pairs = data["pairs"]

    print(f"n_pairs={len(pairs)} source={args.verifier.name}")
    print("padded-bbox overlap vs GT is APPROXIMATE (bbox may extend past component outline).\n")
    print("Per-pair veto comparison (baseline preserved for no_defect/uncertain/failed):")
    _veto_table(pairs, gt_root, gt_entries, args.veto_cutoffs)
    _veto_summary(pairs, gt_root, gt_entries, args.veto_cutoffs)
    _exploratory_sweep(pairs, gt_entries, args.sweep_cutoffs)
    return 0


if __name__ == "__main__":
    sys.exit(main())
