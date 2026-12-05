"""Generate the pairs listed in a manifest and write one dataset directory per split.

Each split directory has the hackathon layout (``inputs.json``, ``ground_truth.json``,
``pairs/<id>/``, ``ground_truth/<id>/``), so ``main.py --inputs <split>/inputs.json`` and the
gallery work unchanged. ``digest.txt`` holds a SHA-256 over every generated file: the same
manifest built online and then offline from the cache must give the same digest.
"""

from __future__ import annotations

import hashlib
import json
from collections import OrderedDict
from pathlib import Path

import cv2
import numpy as np

from roi.datasets.manifest import Manifest, PairPlan
from roi.datasets.synth import GEOMETRY_WARPED, TARGET_SIZE, PairSample, make_pair

SPLITS_FILENAME = "splits.json"
DIGEST_FILENAME = "digest.txt"


class _ImageCache:
    def __init__(self, store, capacity: int = 8) -> None:
        self.store = store
        self.capacity = capacity
        self._items: OrderedDict[tuple[str, bool], np.ndarray] = OrderedDict()

    def get(self, key: str, mask: bool = False) -> np.ndarray:
        item = (key, mask)
        if item in self._items:
            self._items.move_to_end(item)
            return self._items[item]
        value = self.store.read_mask(key) if mask else self.store.read_image(key)
        self._items[item] = value
        if len(self._items) > self.capacity:
            self._items.popitem(last=False)
        return value


def select_pairs(
    manifest: Manifest, splits: list[str] | None = None, limit: int | None = None
) -> list[PairPlan]:
    """Pairs of the chosen splits; ``limit`` keeps the first N per split."""
    chosen: list[PairPlan] = []
    for split in splits or sorted({p.split for p in manifest.pairs}):
        in_split = [p for p in manifest.pairs if p.split == split]
        chosen += in_split[:limit] if limit else in_split
    return chosen


def build_dataset(
    store,
    pairs: list[PairPlan],
    out_dir: Path,
    *,
    size: tuple[int, int] = TARGET_SIZE,
    geometry: str = GEOMETRY_WARPED,
    test_inputs: Path | None = None,
    log=print,
) -> str:
    """Generate ``pairs`` with images from ``store``; return the digest of the output."""
    out_dir = Path(out_dir)
    cache = _ImageCache(store)
    by_split: dict[str, list[PairPlan]] = {}
    for plan in pairs:
        by_split.setdefault(plan.split, []).append(plan)

    written: list[Path] = []
    index: dict[str, str] = {}
    for split, plans in by_split.items():
        split_dir = out_dir / split
        inputs, truth = [], []
        for n, plan in enumerate(plans, 1):
            rng = np.random.default_rng(plan.seed)
            sample = make_pair(
                cache.get(plan.reference),
                cache.get(plan.query),
                cache.get(plan.mask, mask=True) if plan.mask else None,
                rng,
                plan.scenario,
                size=size,
                geometry=geometry,
            )
            rel, files = _write_pair(split_dir, plan.id, sample, int(rng.integers(85, 96)))
            written += files
            inputs.append({"id": plan.id, "reference": rel["reference"], "query": rel["query"]})
            truth.append(
                {
                    "id": plan.id,
                    **rel,
                    "has_change": sample.has_change,
                    "category": sample.category,
                    "width": size[0],
                    "height": size[1],
                    "split": split,
                    "source": {"reference": plan.reference, "query": plan.query, "mask": plan.mask},
                    "augment": {"seed": plan.seed, **sample.params},
                }
            )
            log(f"  [{split}] {n}/{len(plans)} {plan.id} {sample.category}")
        written.append(_write_json(split_dir / "inputs.json", inputs))
        written.append(_write_json(split_dir / "ground_truth.json", truth))
        index[split] = f"{split}/inputs.json"

    if test_inputs is not None and Path(test_inputs).is_file():
        index["test"] = str(Path(test_inputs).resolve())
    _write_json(
        out_dir / SPLITS_FILENAME,
        {"splits": index, "geometry": geometry, "size": list(size), "pairs": len(pairs)},
    )
    digest = digest_files(out_dir, written)
    (out_dir / DIGEST_FILENAME).write_text(digest + "\n", encoding="utf-8")
    return digest


def digest_files(root: Path, files: list[Path]) -> str:
    h = hashlib.sha256()
    for path in sorted(files, key=lambda p: p.relative_to(root).as_posix()):
        h.update(path.relative_to(root).as_posix().encode())
        h.update(path.read_bytes())
    return h.hexdigest()


def _write_pair(
    split_dir: Path, pair_id: str, sample: PairSample, quality: int
) -> tuple[dict[str, str], list[Path]]:
    rel = {
        "reference": f"pairs/{pair_id}/reference.jpg",
        "query": f"pairs/{pair_id}/query.jpg",
        "change_mask": f"ground_truth/{pair_id}/change_mask.png",
        "valid_mask": f"ground_truth/{pair_id}/valid_mask.png",
    }
    images = {
        "reference": (sample.reference, [cv2.IMWRITE_JPEG_QUALITY, 95]),
        "query": (sample.query, [cv2.IMWRITE_JPEG_QUALITY, quality]),
        "change_mask": (sample.change_mask, []),
        "valid_mask": (sample.valid_mask, []),
    }
    files = []
    for name, (image, params) in images.items():
        path = split_dir / rel[name]
        path.parent.mkdir(parents=True, exist_ok=True)
        if not cv2.imwrite(str(path), image, params):
            raise OSError(f"could not write {path}")
        files.append(path)
    return rel, files


def _write_json(path: Path, payload: object) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return path
