"""Prepare extra evaluation pairs from MPI-PCB on Zenodo. ``main.py`` itself stays offline.

Order of use (network needed only for the first three, and only for the files they need)::

    uv run python -m roi.datasets probe              # does Zenodo serve byte ranges? size?
    uv run python -m roi.datasets manifest           # plan pairs -> datasets/mpi_pcb_manifest.json
    uv run python -m roi.datasets build --limit 1    # fetch one pair per split, generate it
    uv run python -m roi.datasets build --limit 1 --offline   # same from cache: same digest

Only the archive members the manifest needs are read, with HTTP Range requests. Downloading
the whole 5.5 GB archive happens only with ``download --full``. Everything goes to
``ROI_DATA_CACHE`` (default ``%LOCALAPPDATA%\\roi-datasets`` on Windows,
``~/.cache/roi-datasets`` elsewhere), outside the repository and OneDrive.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

from roi.datasets import __version__
from roi.datasets.build import build_dataset, select_pairs
from roi.datasets.manifest import DEFAULT_MANIFEST, SPLITS, Manifest, make_manifest
from roi.datasets.mpi_pcb import (
    DEFECT,
    GOOD,
    ArchiveStore,
    CachedStore,
    MemberInfo,
    OfflineError,
    index_images,
    summarize,
)
from roi.datasets.overlap import DEFAULT_THRESHOLD, find_overlaps, thumbnails_of_test_pairs
from roi.datasets.remote import RangeFile, probe_range
from roi.datasets.synth import GEOMETRIES, GEOMETRY_WARPED, SCENARIOS
from roi.datasets.zenodo import (
    MPI_PCB_RECORD_ID,
    ZENODO_API,
    RecordFile,
    ZenodoClient,
    default_cache_dir,
    print_progress,
)
from roi.io import INPUTS_PATH

DEFAULT_FILE = "original_aligned.zip"
EXIT_USAGE = 2


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m roi.datasets",
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("--cache", type=Path, default=default_cache_dir(), help="cache folder")
    parser.add_argument("--record", default=MPI_PCB_RECORD_ID, help="Zenodo record id")
    parser.add_argument("--api-url", default=ZENODO_API, help=argparse.SUPPRESS)
    parser.add_argument("--file", default=DEFAULT_FILE, help="archive name in the record")
    parser.add_argument(
        "--archive",
        type=Path,
        help="use a local zip or extracted folder instead of reading Zenodo over the network",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    sub.add_parser("files", help="list the files of the Zenodo record")

    probe = sub.add_parser("probe", help="check Range support, list archive, time a sample")
    probe.add_argument("--sample", type=int, default=2, help="images to fetch for timing")

    man = sub.add_parser("manifest", help="plan pairs and write the manifest JSON")
    man.add_argument("--out", type=Path, default=DEFAULT_MANIFEST)
    man.add_argument("--n-clean", type=int, default=100, help="pairs without a defect")
    man.add_argument("--n-defect", type=int, default=100, help="pairs with a real defect")
    man.add_argument("--val-fraction", type=float, default=0.3)
    man.add_argument("--seed", type=int, default=2026)
    man.add_argument(
        "--scenarios",
        default="mild=1,apparent=1,occluded=1",
        help=f"weights for {', '.join(SCENARIOS)}",
    )
    man.add_argument(
        "--test-inputs",
        type=Path,
        default=INPUTS_PATH,
        help="hackathon pairs; photographs that match them are excluded",
    )
    man.add_argument("--overlap-threshold", type=float, default=DEFAULT_THRESHOLD)
    man.add_argument("--no-overlap-check", action="store_true")

    build = sub.add_parser("build", help="generate the manifest's pairs (fetching what is missing)")
    build.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    build.add_argument("--out", type=Path, help="default: <cache>/pairs/<geometry>")
    build.add_argument("--split", choices=SPLITS, action="append", help="repeatable")
    build.add_argument("--limit", type=int, help="first N pairs per split (trial runs)")
    build.add_argument(
        "--geometry",
        choices=GEOMETRIES,
        default=GEOMETRY_WARPED,
        help="warped: whole pipeline incl. alignment; aligned: detection only",
    )
    build.add_argument("--size", default="2048x1408", help="WIDTHxHEIGHT of the pairs")
    build.add_argument("--offline", action="store_true", help="use only the cache, no network")
    build.add_argument("--test-inputs", type=Path, default=INPUTS_PATH)

    dl = sub.add_parser("download", help="download the WHOLE archive (only with --full)")
    dl.add_argument("--full", action="store_true", help="yes, download all of it")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    print(f"roi.datasets {__version__}")
    try:
        return COMMANDS[args.command](args)
    except OfflineError as err:
        print(f"offline: {err}. Run the same command without --offline first.", file=sys.stderr)
        return EXIT_USAGE
    except ValueError as err:
        print(f"error: {err}", file=sys.stderr)
        return EXIT_USAGE


# --- helpers ---------------------------------------------------------------------------------


def _record_file(args) -> RecordFile:
    files = {f.key: f for f in ZenodoClient(api_url=args.api_url).list_files(args.record)}
    if args.file not in files:
        raise SystemExit(f"no file {args.file!r} in record {args.record}: {', '.join(files)}")
    return files[args.file]


def _members_dir(args) -> Path:
    return args.cache / "zenodo" / args.record / args.file


def _open_archive(args) -> tuple[ArchiveStore, dict]:
    """Local archive if given, else the remote zip over HTTP Range."""
    if args.archive is not None:
        return ArchiveStore(args.archive), {"file": args.file, "local": str(args.archive)}
    record_file = _record_file(args)
    probe = probe_range(record_file.url)
    if not probe.supports_ranges:
        raise SystemExit(
            f"{record_file.url} answered {probe.status}, not 206: no partial reads. "
            "Use 'download --full' and pass --archive, or ask before downloading 5.5 GB."
        )
    remote = RangeFile(probe.url, probe.size or record_file.size)
    source = {
        "record": args.record,
        "file": args.file,
        "size": record_file.size,
        "checksum": record_file.checksum,
    }
    return ArchiveStore(remote), source


def _crc(members: dict[str, MemberInfo]) -> dict[str, int]:
    return {k: m.crc32 for k, m in members.items()}


def _scenario_weights(text: str) -> dict[str, float]:
    weights = {}
    for item in text.split(","):
        name, _, value = item.partition("=")
        weights[name.strip()] = float(value or 1)
    unknown = set(weights) - set(SCENARIOS)
    if unknown:
        raise SystemExit(f"unknown scenarios: {sorted(unknown)}")
    return weights


# --- commands --------------------------------------------------------------------------------


def cmd_files(args) -> int:
    for f in ZenodoClient(api_url=args.api_url).list_files(args.record):
        print(f"{f.key:30s} {f.size / 2**30:7.2f} GiB  {f.checksum}")
    return 0


def cmd_probe(args) -> int:
    record_file = _record_file(args)
    print(f"file: {record_file.key}, {record_file.size / 2**30:.2f} GiB, {record_file.checksum}")
    print(f"url:  {record_file.url}")
    probe = probe_range(record_file.url)
    print(f"Range bytes=0-1023 -> HTTP {probe.status}; Content-Range: {probe.content_range!r}; ")
    print(f"Accept-Ranges: {probe.accept_ranges!r}; final url: {probe.url}")
    if not probe.supports_ranges:
        print("NO partial reads: only a full download would work. Stop here and decide.")
        return 1
    print("OK: server answers 206 Partial Content.")

    remote = RangeFile(probe.url, probe.size or record_file.size)
    t0 = time.perf_counter()
    store = ArchiveStore(remote)
    members = store.members()
    print(
        f"central directory: {len(members)} entries, {remote.bytes_fetched / 2**20:.2f} MiB "
        f"in {remote.requests} requests, {time.perf_counter() - t0:.1f} s"
    )
    sources = index_images(list(members))
    print(summarize(sources, members))
    _save_index(args, members)

    cache = CachedStore(_members_dir(args), source=store, crc32=_crc(members))
    goods = [s for s in sources if s.kind == GOOD][: max(1, args.sample // 2)]
    defects = [s for s in sources if s.kind == DEFECT][: max(1, args.sample - len(goods))]
    for s in goods + defects:
        t0 = time.perf_counter()
        image = cache.read_image(s.key)
        if s.mask_key:
            cache.read_mask(s.mask_key)
        print(
            f"sample {s.kind:6s} {s.key}: {image.shape[1]}x{image.shape[0]}, "
            f"{time.perf_counter() - t0:.1f} s"
        )
    mean = cache.bytes_fetched / max(1, len(goods) + len(defects))
    print(f"fetched {cache.bytes_fetched / 2**20:.1f} MiB for {len(goods) + len(defects)} images")
    for pairs in (20, 100, 200):
        frames = min(len(sources), int(pairs * 1.3))  # references are reused across pairs
        print(f"estimate for {pairs} pairs: ~{frames * mean / 2**30:.2f} GiB")
    return 0


def _save_index(args, members: dict[str, MemberInfo]) -> None:
    path = _members_dir(args).with_name(args.file + ".index.json")
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {k: [m.compressed_size, m.size, m.crc32] for k, m in members.items()}
    path.write_text(json.dumps(payload), encoding="utf-8")


def cmd_manifest(args) -> int:
    weights = _scenario_weights(args.scenarios)
    store, source = _open_archive(args)
    members = store.members()
    sources = index_images(list(members))
    print(summarize(sources, members))
    cache = CachedStore(_members_dir(args), source=store, crc32=_crc(members))

    plan_args = dict(
        source=source,
        n_clean=args.n_clean,
        n_defect=args.n_defect,
        val_fraction=args.val_fraction,
        seed=args.seed,
        scenario_weights=weights,
        notes={
            "splits": "calibration: tune thresholds; validation: frozen config, run once",
            "test": "the hackathon pairs (REalityOrIlusion/), never used for tuning",
        },
    )
    excluded: set[str] = set()
    manifest = make_manifest(sources, members, **plan_args)
    if not args.no_overlap_check and args.test_inputs.is_file():
        thumbs = thumbnails_of_test_pairs(args.test_inputs)
        checked: set[str] = set()
        for round_ in range(1, 6):
            frames = {k for p in manifest.pairs for k in (p.reference, p.query)} - checked
            if not frames:
                break
            todo = [s for s in sources if s.key in frames]
            print(f"overlap check round {round_}: {len(todo)} photographs (fetching them)")
            new, _ = find_overlaps(cache, todo, thumbs, args.overlap_threshold)
            checked |= frames
            if not new:
                break
            excluded |= new
            print(f"  excluded {len(new)} photographs that match test pairs; replanning")
            manifest = make_manifest(sources, members, excluded=excluded, **plan_args)
    elif not args.no_overlap_check:
        print(f"warning: {args.test_inputs} not found, overlap with test pairs NOT checked")

    manifest.save(args.out)
    n = {s: sum(p.split == s for p in manifest.pairs) for s in SPLITS}
    print(
        f"wrote {args.out}: {len(manifest.pairs)} pairs {n}, {len(manifest.keys())} archive "
        f"files, {manifest.download_bytes() / 2**30:.2f} GiB to fetch for a full build"
    )
    return 0


def cmd_build(args) -> int:
    manifest = Manifest.load(args.manifest)
    if args.offline:
        source_store = None
    else:
        source_store, _ = _open_archive(args)
    store = CachedStore(_members_dir(args), source=source_store, crc32=manifest.crc32())
    pairs = select_pairs(manifest, args.split, args.limit)
    width, _, height = args.size.lower().partition("x")
    out = args.out or args.cache / "pairs" / args.geometry
    print(f"building {len(pairs)} pairs ({args.geometry}) -> {out}")
    digest = build_dataset(
        store,
        pairs,
        out,
        size=(int(width), int(height)),
        geometry=args.geometry,
        test_inputs=args.test_inputs,
    )
    print(
        f"cache: {store.hits} hits, {store.misses} fetched "
        f"({store.bytes_fetched / 2**20:.1f} MiB){' [offline]' if args.offline else ''}"
    )
    print(f"digest: {digest}")
    print(f"run: uv run python main.py --inputs {out / pairs[0].split / 'inputs.json'}")
    return 0


def cmd_download(args) -> int:
    if not args.full:
        print(
            "refusing: this downloads the whole archive (5.5 GB for original_aligned.zip). "
            "Normally 'build' reads only the needed files. Add --full to really download.",
            file=sys.stderr,
        )
        return EXIT_USAGE
    record_file = _record_file(args)
    dest = args.cache / "downloads"
    print(f"downloading {record_file.key} ({record_file.size / 2**30:.2f} GiB) -> {dest}")
    path = ZenodoClient(api_url=args.api_url).download(record_file, dest, progress=print_progress)
    print(f"ok, md5 verified: {path}\nuse it with: --archive {path}")
    return 0


COMMANDS = {
    "files": cmd_files,
    "probe": cmd_probe,
    "manifest": cmd_manifest,
    "build": cmd_build,
    "download": cmd_download,
}


if __name__ == "__main__":
    sys.exit(main())
