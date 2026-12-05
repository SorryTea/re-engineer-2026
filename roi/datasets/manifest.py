"""The pair manifest: a small, committed JSON that fixes every extra pair.

For each pair it stores the id, the in-archive paths of reference, query and mask, the
split (``calibration`` or ``validation``), the augmentation scenario and seed. It also
stores the CRC-32 of every archive member it uses, so cached files can be verified offline.

Rules (checked by :func:`validate_manifest`):
- no source photograph is used in both splits, even in different pairs;
- calibration is for tuning thresholds, validation runs the frozen configuration once.

MPI-PCB photographs a single board, so splitting "by board" is impossible; splitting by
source photograph is the strictest option. Modified photographs are grouped by modification
type when the archive has at least three types.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Iterable
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np

from roi.datasets.mpi_pcb import DEFECT, GOOD, MemberInfo, SourceImage
from roi.datasets.synth import SCENARIOS

CALIBRATION = "calibration"
VALIDATION = "validation"
SPLITS = (CALIBRATION, VALIDATION)
MANIFEST_VERSION = 1
DEFAULT_MANIFEST = Path("datasets") / "mpi_pcb_manifest.json"


@dataclass(frozen=True)
class PairPlan:
    id: str
    split: str
    reference: str
    query: str
    mask: str | None
    scenario: str
    seed: int


@dataclass
class Manifest:
    source: dict  # record, file, url-independent identity of the archive
    seed: int
    pairs: list[PairPlan]
    members: dict[str, dict] = field(default_factory=dict)  # key -> {crc32, compressed_size}
    excluded: list[str] = field(default_factory=list)
    notes: dict = field(default_factory=dict)
    version: int = MANIFEST_VERSION

    def crc32(self) -> dict[str, int]:
        return {k: int(v["crc32"]) for k, v in self.members.items()}

    def keys(self) -> list[str]:
        out = []
        for p in self.pairs:
            out += [p.reference, p.query] + ([p.mask] if p.mask else [])
        return sorted(set(out))

    def download_bytes(self) -> int:
        return sum(int(self.members[k]["compressed_size"]) for k in self.keys())

    def to_json(self) -> dict:
        return {
            "version": self.version,
            "source": self.source,
            "seed": self.seed,
            "notes": self.notes,
            "excluded": sorted(self.excluded),
            "pairs": [asdict(p) for p in self.pairs],
            "members": dict(sorted(self.members.items())),
        }

    def save(self, path: Path) -> None:
        validate_manifest(self)
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(self.to_json(), indent=1) + "\n", encoding="utf-8")

    @classmethod
    def load(cls, path: Path) -> Manifest:
        raw = json.loads(Path(path).read_text(encoding="utf-8"))
        if raw.get("version") != MANIFEST_VERSION:
            raise ValueError(f"{path}: unsupported manifest version {raw.get('version')}")
        manifest = cls(
            source=raw["source"],
            seed=raw["seed"],
            pairs=[PairPlan(**p) for p in raw["pairs"]],
            members=raw.get("members", {}),
            excluded=raw.get("excluded", []),
            notes=raw.get("notes", {}),
        )
        validate_manifest(manifest)
        return manifest


def validate_manifest(manifest: Manifest) -> None:
    ids = [p.id for p in manifest.pairs]
    if len(ids) != len(set(ids)):
        raise ValueError("duplicate pair ids in manifest")
    frames: dict[str, set[str]] = {s: set() for s in SPLITS}
    for p in manifest.pairs:
        if p.split not in SPLITS:
            raise ValueError(f"{p.id}: unknown split {p.split!r}")
        if p.scenario not in SCENARIOS:
            raise ValueError(f"{p.id}: unknown scenario {p.scenario!r}")
        frames[p.split] |= {p.reference, p.query}
    shared = frames[CALIBRATION] & frames[VALIDATION]
    if shared:
        raise ValueError(f"photographs in both splits: {sorted(shared)[:5]}")
    leaked = set(manifest.excluded) & (frames[CALIBRATION] | frames[VALIDATION])
    if leaked:
        raise ValueError(f"excluded photographs used in pairs: {sorted(leaked)[:5]}")
    missing = [k for k in manifest.keys() if manifest.members and k not in manifest.members]
    if missing:
        raise ValueError(f"members without CRC-32: {missing[:5]}")


def stable_fraction(text: str, salt: str) -> float:
    digest = hashlib.sha256(f"{salt}:{text}".encode()).digest()
    return int.from_bytes(digest[:8], "big") / 2**64


def assign_splits(sources: list[SourceImage], val_fraction: float, salt: str) -> dict[str, str]:
    """Map source key -> split. Defects are grouped by category if there are >= 3 of them."""
    defect_categories = {s.category for s in sources if s.kind == DEFECT}
    by_category = len(defect_categories) >= 3
    out = {}
    for s in sources:
        group = s.category if (s.kind == DEFECT and by_category) else s.key
        frac = stable_fraction(f"{s.kind}/{group}", salt)
        out[s.key] = VALIDATION if frac < val_fraction else CALIBRATION
    return out


def plan_pairs(
    sources: list[SourceImage],
    *,
    n_clean: int,
    n_defect: int,
    val_fraction: float,
    seed: int,
    scenario_weights: dict[str, float] | None = None,
    excluded: Iterable[str] = (),
) -> list[PairPlan]:
    excluded = set(excluded)
    usable = [s for s in sources if s.key not in excluded]
    split_of = assign_splits(usable, val_fraction, salt=str(seed))
    rng = np.random.default_rng(seed)
    weights = scenario_weights or {name: 1.0 for name in SCENARIOS}
    names = [n for n in SCENARIOS if weights.get(n, 0) > 0]
    probs = np.array([weights[n] for n in names], dtype=float)
    probs /= probs.sum()

    plans: list[PairPlan] = []
    for split, share in ((CALIBRATION, 1 - val_fraction), (VALIDATION, val_fraction)):
        goods = sorted(s.key for s in usable if s.kind == GOOD and split_of[s.key] == split)
        defects = sorted(
            (s for s in usable if s.kind == DEFECT and split_of[s.key] == split),
            key=lambda s: s.key,
        )
        want_clean = round(n_clean * share)
        want_defect = round(n_defect * share)
        if len(goods) < 2:
            if want_clean or want_defect:
                raise ValueError(f"{split}: need at least 2 clean images, have {len(goods)}")
            continue
        prefix = "mpi_cal" if split == CALIBRATION else "mpi_val"
        counter = 0

        def add(reference: str, query: str, mask: str | None) -> None:
            nonlocal counter
            plans.append(
                PairPlan(
                    id=f"{prefix}_{counter:04d}",
                    split=split,
                    reference=reference,
                    query=query,
                    mask=mask,
                    scenario=str(rng.choice(names, p=probs)),
                    seed=int(rng.integers(2**31)),
                )
            )
            counter += 1

        for _ in range(want_clean):
            ref, qry = rng.choice(len(goods), size=2, replace=False)
            add(goods[ref], goods[qry], None)
        if want_defect and not defects:
            raise ValueError(f"{split}: no defect images available")
        order = rng.permutation(len(defects)) if defects else []
        for k in range(want_defect):
            src = defects[order[k % len(defects)]]
            add(goods[int(rng.integers(len(goods)))], src.key, src.mask_key)
    return plans


def make_manifest(
    sources: list[SourceImage],
    members: dict[str, MemberInfo],
    *,
    source: dict,
    n_clean: int,
    n_defect: int,
    val_fraction: float,
    seed: int,
    scenario_weights: dict[str, float] | None = None,
    excluded: Iterable[str] = (),
    notes: dict | None = None,
) -> Manifest:
    excluded = sorted(set(excluded))
    pairs = plan_pairs(
        sources,
        n_clean=n_clean,
        n_defect=n_defect,
        val_fraction=val_fraction,
        seed=seed,
        scenario_weights=scenario_weights,
        excluded=excluded,
    )
    manifest = Manifest(source=source, seed=seed, pairs=pairs, excluded=excluded, notes=notes or {})
    manifest.members = {
        k: {"crc32": members[k].crc32, "compressed_size": members[k].compressed_size}
        for k in manifest.keys()
    }
    validate_manifest(manifest)
    return manifest
