"""CLI for the optional candidate verifier.

Runs the shared alignment + detector on every requested pair, extracts padded
bounding-box crops for each retained connected component, and (if the
``verify`` extras are installed) scores each candidate's reference/query crops
by cosine similarity in MobileNetV3-Small feature space.

The verifier is a diagnostics-only overlay in this pass. ``results.json``,
masks, decisions and alignment are not modified — this script writes a
separate JSON file with per-candidate geometry, comparable coverage, similarity
score or skip reason, and verification runtime.

Example::

    uv sync --extra verify
    uv run --locked python verify.py \\
        --inputs REalityOrIlusion/inputs.json \\
        --out verifier.json

Pass ``--ids ...`` to restrict the run, ``--no-backend`` to emit geometry only
without loading the model, ``--pad``/``--min-coverage`` to tune the crop.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from dataclasses import asdict
from pathlib import Path

from roi.align import align
from roi.contracts import AlignStatus
from roi.io import DATA_DIR, load_pairs, read_image
from roi.verify import (
    _DEFAULT_MIN_COVERAGE,
    _DEFAULT_PAD,
    is_available,
    load_backend,
    verify_candidates,
)

try:
    from roi.detect import detect_change
except ImportError as exc:  # pragma: no cover
    raise SystemExit(f"cannot import detector: {exc}") from None


def _process_pair(pair, backend, pad: int, min_coverage: float) -> dict:
    """Align, detect, then verify one pair; return a plain-dict record."""
    start = time.perf_counter()
    reference = read_image(pair.reference)
    query = read_image(pair.query)
    alignment = align(reference, query)

    out: dict = {
        "id": pair.id,
        "align_status": alignment.status.value,
        "candidates": [],
    }

    if alignment.status is AlignStatus.FAILED:
        out["note"] = "alignment-failed; detector not run"
        out["runtime_s"] = round(time.perf_counter() - start, 3)
        return out

    detection = detect_change(alignment.aligned_reference, query, alignment.valid_mask)
    out["decision"] = detection.decision
    out["n_candidates"] = len(detection.candidates)

    records = verify_candidates(
        alignment.aligned_reference,
        query,
        alignment.valid_mask,
        detection.candidates,
        backend=backend,
        pad=pad,
        min_coverage=min_coverage,
    )
    out["candidates"] = [asdict(r) for r in records]
    out["runtime_s"] = round(time.perf_counter() - start, 3)
    return out


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--inputs",
        type=Path,
        default=DATA_DIR / "inputs.json",
        help="path to inputs.json (default: team DATA_DIR/inputs.json)",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=Path("verifier.json"),
        help="output JSON path (default: verifier.json next to cwd)",
    )
    parser.add_argument(
        "--ids",
        nargs="*",
        default=None,
        help="restrict to these pair ids (default: all pairs in inputs.json)",
    )
    parser.add_argument(
        "--pad",
        type=int,
        default=_DEFAULT_PAD,
        help=f"pixels of padding around each candidate bbox (default: {_DEFAULT_PAD})",
    )
    parser.add_argument(
        "--min-coverage",
        type=float,
        default=_DEFAULT_MIN_COVERAGE,
        help=(
            "minimum comparable coverage of a padded crop; candidates below "
            f"this are recorded unverified (default: {_DEFAULT_MIN_COVERAGE})"
        ),
    )
    parser.add_argument(
        "--no-backend",
        action="store_true",
        help="emit geometry diagnostics only; do not load the feature extractor",
    )
    args = parser.parse_args(argv)

    pairs = load_pairs(args.inputs)
    if args.ids:
        wanted = set(args.ids)
        pairs = tuple(p for p in pairs if p.id in wanted)
        missing = wanted - {p.id for p in pairs}
        if missing:
            print(f"warning: ids not in inputs: {sorted(missing)}", file=sys.stderr)

    backend = None
    backend_info: dict = {"requested": not args.no_backend, "loaded": False}
    if not args.no_backend:
        if not is_available():
            print(
                "verify extras not installed; emitting unverified records. "
                "run `uv sync --extra verify` to enable the model.",
                file=sys.stderr,
            )
            backend_info["reason"] = "extras-missing"
        else:
            t0 = time.perf_counter()
            backend = load_backend()
            backend_info["loaded"] = True
            backend_info["name"] = backend.name
            backend_info["load_time_s"] = round(time.perf_counter() - t0, 3)

    payload: dict = {
        "inputs": str(args.inputs),
        "pad": args.pad,
        "min_coverage": args.min_coverage,
        "backend": backend_info,
        "pairs": [],
    }
    for pair in pairs:
        rec = _process_pair(pair, backend, args.pad, args.min_coverage)
        payload["pairs"].append(rec)
        scored = sum(1 for c in rec["candidates"] if c.get("status") == "scored")
        print(
            f"{pair.id}  align={rec['align_status']:9s}  "
            f"candidates={rec.get('n_candidates', 0):3d}  scored={scored:3d}  "
            f"{rec['runtime_s']:5.2f}s",
            flush=True,
        )

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(f"wrote {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
