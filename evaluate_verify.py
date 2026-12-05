"""Offline evaluator for verifier.json diagnostics against ground_truth.json.

For each verified pair, matches each retained candidate against the annotated
change mask inside the GT comparable area and prints a per-candidate line with
area, coverage, similarity, GT-overlap pixels, and a "hits-defect" verdict.
Also prints a per-pair summary and an offline cutoff table that counts, at
each similarity cutoff, how many candidates per pair would be rejected and
whether any defect-covering candidate would be lost.

Overlap uses the candidate's padded bbox against the GT change mask (labelled
as *approximate*: bboxes may extend past the component outline). Ground truth
is never used in the prediction path.

Example::

    uv run --locked python evaluate_verify.py \\
        --verifier verifier.json \\
        --ground-truth REalityOrIlusion/ground_truth.json \\
        --cutoffs 0.6 0.7 0.8 0.9
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np


def _overlap(mask: np.ndarray, bbox: tuple[int, int, int, int]) -> int:
    """Number of pixels inside ``bbox`` where ``mask > 127``."""
    x, y, w, h = bbox
    patch = mask[y : y + h, x : x + w]
    if patch.size == 0:
        return 0
    return int((patch > 127).sum())


def _score_pair(pair: dict, gt_entry: dict | None, gt_root: Path, cutoffs: list[float]) -> dict:
    result: dict = {"id": pair["id"], "align_status": pair["align_status"]}
    cands = pair.get("candidates", [])
    gt_change: np.ndarray | None = None
    gt_valid: np.ndarray | None = None
    if gt_entry is not None and gt_entry.get("has_change"):
        gt_change = cv2.imread(str(gt_root / gt_entry["change_mask"]), cv2.IMREAD_GRAYSCALE)
        gt_valid = cv2.imread(str(gt_root / gt_entry["valid_mask"]), cv2.IMREAD_GRAYSCALE)
        if gt_change is not None and gt_valid is not None:
            gt_defect = ((gt_change > 127) & (gt_valid > 127)).astype(np.uint8) * 255
        else:
            gt_defect = None
    else:
        gt_defect = None

    enriched = []
    for c in cands:
        bbox = tuple(c["bbox"])
        hit = _overlap(gt_defect, bbox) if gt_defect is not None else 0
        enriched.append(
            {
                "raw_bbox": c["raw_bbox"],
                "bbox": list(bbox),
                "area": c["area"],
                "coverage": c["coverage"],
                "similarity": c["similarity"],
                "status": c["status"],
                "reason": c["reason"],
                "hits_defect": bool(hit > 0),
                "overlap_px": hit,
            }
        )
    result["gt_has_change"] = bool(gt_entry.get("has_change")) if gt_entry else None
    result["candidates"] = enriched
    result["n_candidates"] = len(enriched)
    result["n_hits_defect"] = sum(1 for e in enriched if e["hits_defect"])

    # Offline cutoffs: per-pair count of candidates that would survive each cutoff
    # (survive = similarity < cutoff, i.e. "look different, keep as defect candidate"),
    # and whether at least one surviving candidate covers the GT defect.
    sweeps = []
    for t in cutoffs:
        surviving = [e for e in enriched if (e["similarity"] is None) or (e["similarity"] < t)]
        surviving_hit = any(e["hits_defect"] for e in surviving)
        sweeps.append(
            {
                "cutoff": t,
                "n_survive": len(surviving),
                "defect_covered": surviving_hit if gt_defect is not None else None,
            }
        )
    result["cutoffs"] = sweeps
    return result


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--verifier", required=True, type=Path)
    parser.add_argument("--ground-truth", required=True, type=Path)
    parser.add_argument(
        "--cutoffs",
        nargs="*",
        type=float,
        default=[0.50, 0.60, 0.70, 0.80, 0.85, 0.90],
    )
    parser.add_argument("--json", type=Path, default=None, help="dump enriched JSON")
    args = parser.parse_args(argv)

    data = json.loads(args.verifier.read_text())
    gt_entries = {g["id"]: g for g in json.loads(args.ground_truth.read_text())}
    gt_root = args.ground_truth.parent

    enriched_pairs = []
    for pair in data["pairs"]:
        enriched_pairs.append(_score_pair(pair, gt_entries.get(pair["id"]), gt_root, args.cutoffs))

    print(
        f"{'id':10s} {'gt':3s} {'align':9s} {'ncand':>5s} {'hit_def':>7s} "
        f"{'top_sim':>7s} {'min_sim':>7s} {'max_sim':>7s}"
    )
    for p in enriched_pairs:
        sims = [c["similarity"] for c in p["candidates"] if c["similarity"] is not None]
        top = p["candidates"][0] if p["candidates"] else None
        print(
            f"{p['id']:10s} {str(p['gt_has_change'])[:3]:3s} {p['align_status']:9s} "
            f"{p['n_candidates']:5d} {p['n_hits_defect']:7d} "
            f"{(top['similarity'] if top and top['similarity'] is not None else float('nan')):7.3f}"
            f" {(min(sims) if sims else float('nan')):7.3f}"
            f" {(max(sims) if sims else float('nan')):7.3f}"
        )

    # Pair-level FP/FN counts per cutoff:
    # - a pair is "predicted defect" iff AT LEAST ONE candidate survives the cutoff,
    # - "defect still localised" iff at least one surviving candidate overlaps GT.
    header = f"\n{'cutoff':>7s} {'FP':>4s} {'TN':>4s} {'TP':>4s} {'FN':>4s} {'lost':>18s}"
    print(header)
    for i, t in enumerate(args.cutoffs):
        tp = tn = fp = fn = 0
        lost = []
        for p in enriched_pairs:
            if p["align_status"] != "ok":
                continue
            pred = p["cutoffs"][i]["n_survive"] > 0
            gt = bool(p["gt_has_change"])
            if gt and pred:
                tp += 1
                if p["cutoffs"][i]["defect_covered"] is False:
                    lost.append(p["id"])
            elif gt and not pred:
                fn += 1
                lost.append(p["id"])
            elif pred and not gt:
                fp += 1
            else:
                tn += 1
        print(f"{t:7.2f} {fp:4d} {tn:4d} {tp:4d} {fn:4d}  {','.join(lost) if lost else '-'}")

    if args.json:
        args.json.write_text(json.dumps(enriched_pairs, indent=2) + "\n", encoding="utf-8")
        print(f"\nwrote {args.json}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
