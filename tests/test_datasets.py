"""Dataset layer, fully offline: Zenodo is a local HTTP server, the archive a tiny zip.

The last test is the acceptance flow: probe -> manifest -> build one pair over "network" ->
build again with --offline from the cache -> identical digest.
"""

import hashlib
import io
import json
import threading
import zipfile
from functools import partial
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import cv2
import numpy as np
import pytest

from roi.contracts import MASK_ON, validate_mask_pair
from roi.datasets.__main__ import main as datasets_main
from roi.datasets.build import build_dataset, select_pairs
from roi.datasets.manifest import (
    CALIBRATION,
    VALIDATION,
    Manifest,
    PairPlan,
    make_manifest,
    plan_pairs,
    validate_manifest,
)
from roi.datasets.mpi_pcb import (
    DEFECT,
    GOOD,
    ArchiveStore,
    CachedStore,
    IntegrityError,
    OfflineError,
    SourceImage,
    index_images,
)
from roi.datasets.overlap import similarity, thumbnail
from roi.datasets.remote import RangeFile, RangeNotSupportedError, probe_range
from roi.datasets.synth import make_pair
from roi.datasets.zenodo import ChecksumError, ZenodoClient, parse_record_files
from roi.io import load_pairs

SIZE = (256, 176)


# --- synthetic boards and archive --------------------------------------------------------------


def board(seed: int, shape=(352, 512)) -> np.ndarray:
    """A textured "PCB": the same component layout for every seed, different sensor noise."""
    layout = np.random.default_rng(0)
    img = np.full((*shape, 3), (60, 110, 40), np.uint8)
    for _ in range(120):
        y, x = layout.integers(0, shape[0] - 20), layout.integers(0, shape[1] - 30)
        h, w = layout.integers(5, 20), layout.integers(8, 30)
        img[y : y + h, x : x + w] = layout.integers(0, 255, size=3)
    noise = np.random.default_rng(seed).normal(0, 3, img.shape)
    return np.clip(img + noise, 0, 255).astype(np.uint8)


def with_defect(seed: int) -> tuple[np.ndarray, np.ndarray]:
    img = board(seed)
    mask = np.zeros(img.shape[:2], np.uint8)
    img[150:190, 200:260] = (20, 20, 20)
    mask[150:190, 200:260] = MASK_ON
    return img, mask


def png(image: np.ndarray) -> bytes:
    return cv2.imencode(".png", image)[1].tobytes()


def make_archive(path: Path) -> Path:
    with zipfile.ZipFile(path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for i in range(10):
            zf.writestr(f"MPI/train/good/{i:03d}.png", png(board(i)))
        for i in range(4):
            img, mask = with_defect(100 + i)
            zf.writestr(f"MPI/test/fraud/{i:03d}.png", png(img))
            # MPI-PCB source masks encode the defect as BLACK on a white background.
            zf.writestr(f"MPI/ground_truth/fraud/{i:03d}_mask.png", png(255 - mask))
        zf.writestr("__MACOSX/MPI/._junk.png", b"junk")
    return path


@pytest.fixture
def archive(tmp_path: Path) -> Path:
    return make_archive(tmp_path / "original_aligned.zip")


# --- fake Zenodo -----------------------------------------------------------------------------


class RangeHandler(SimpleHTTPRequestHandler):
    """Static files with single byte-range support, like Zenodo's file endpoint."""

    ranges = True

    def log_message(self, *args: object) -> None:
        pass

    def do_GET(self) -> None:  # noqa: N802
        path = Path(self.translate_path(self.path))
        if not path.is_file():
            self.send_error(404)
            return
        data = path.read_bytes()
        header = self.headers.get("Range")
        if header and self.ranges:
            first, _, last = header.removeprefix("bytes=").partition("-")
            start = int(first)
            end = min(int(last) if last else len(data) - 1, len(data) - 1)
            if start >= len(data):
                self.send_error(416)
                return
            body = data[start : end + 1]
            self.send_response(206)
            self.send_header("Content-Range", f"bytes {start}-{end}/{len(data)}")
        else:
            body = data
            self.send_response(200)
        self.send_header("Accept-Ranges", "bytes" if self.ranges else "none")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)


class NoRangeHandler(RangeHandler):
    ranges = False


def serve(root: Path, handler=RangeHandler):
    httpd = ThreadingHTTPServer(("127.0.0.1", 0), partial(handler, directory=str(root)))
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    return httpd, f"http://127.0.0.1:{httpd.server_port}"


def publish(root: Path, base: str, name: str, payload: bytes, md5: str | None = None) -> None:
    (root / "files").mkdir(parents=True, exist_ok=True)
    (root / "api" / "records").mkdir(parents=True, exist_ok=True)
    (root / "files" / name).write_bytes(payload)
    record = {
        "files": [
            {
                "key": name,
                "size": len(payload),
                "checksum": f"md5:{md5 or hashlib.md5(payload).hexdigest()}",
                "links": {"self": f"{base}/files/{name}"},
            }
        ]
    }
    (root / "api" / "records" / "1").write_text(json.dumps(record))


@pytest.fixture
def zenodo(tmp_path: Path):
    root = tmp_path / "srv"
    root.mkdir()
    httpd, base = serve(root)
    yield root, base
    httpd.shutdown()


# --- Zenodo client and Range reads -----------------------------------------------------------


def test_parse_record_files_accepts_both_api_shapes() -> None:
    legacy = {"files": [{"key": "a.zip", "size": 3, "checksum": "md5:AB", "links": {}}]}
    rdm = {"files": {"entries": {"a.zip": {"key": "a.zip", "size": 3, "checksum": "md5:ab"}}}}
    for record in (legacy, rdm):
        (f,) = parse_record_files(record, "https://z/api", "9")
        assert (f.key, f.size, f.md5) == ("a.zip", 3, "ab")
        assert f.url == "https://z/api/records/9/files/a.zip/content"


def test_full_download_resumes_and_checks_md5(zenodo, tmp_path: Path) -> None:
    root, base = zenodo
    payload = bytes(range(256)) * 4000
    publish(root, base, "data.zip", payload)
    cache = tmp_path / "cache"
    cache.mkdir()
    (cache / "data.zip.part").write_bytes(payload[:300_000])
    seen: list[int] = []

    client = ZenodoClient(api_url=f"{base}/api")
    (file,) = client.list_files("1")
    path = client.download(file, cache, progress=lambda done, total: seen.append(done))

    assert path.read_bytes() == payload
    assert seen[0] > 300_000  # continued instead of restarting


def test_full_download_rejects_bad_checksum(zenodo, tmp_path: Path) -> None:
    root, base = zenodo
    publish(root, base, "data.zip", b"x" * 1000, md5="0" * 32)
    client = ZenodoClient(api_url=f"{base}/api")
    (file,) = client.list_files("1")
    with pytest.raises(ChecksumError):
        client.download(file, tmp_path / "cache")
    assert not any((tmp_path / "cache").iterdir())


def test_probe_and_range_file_read_a_zip_member(zenodo, archive: Path) -> None:
    root, base = zenodo
    data = archive.read_bytes()
    publish(root, base, "original_aligned.zip", data)

    probe = probe_range(f"{base}/files/original_aligned.zip")
    assert probe.supports_ranges and probe.size == len(data)

    remote = RangeFile(probe.url, probe.size, block_size=4096)
    with ArchiveStore(remote) as store:
        key = "MPI/test/fraud/001.png"
        assert store.read_bytes(key) == zipfile.ZipFile(archive).read(key)
    assert remote.bytes_fetched < len(data)  # only the directory and one member


def test_range_file_refuses_server_without_ranges(tmp_path: Path) -> None:
    root = tmp_path / "srv"
    (root / "files").mkdir(parents=True)
    (root / "files" / "a.bin").write_bytes(b"z" * 5000)
    httpd, base = serve(root, NoRangeHandler)
    try:
        probe = probe_range(f"{base}/files/a.bin")
        assert not probe.supports_ranges and probe.status == 200
        with pytest.raises(RangeNotSupportedError):
            RangeFile(f"{base}/files/a.bin", 5000).read(10)
    finally:
        httpd.shutdown()


def test_range_file_retries_after_connection_reset(zenodo, monkeypatch) -> None:
    from roi.datasets import remote

    root, base = zenodo
    data = bytes(range(256)) * 100
    publish(root, base, "a.bin", data)
    real, calls = remote._request, []

    def flaky(url, start, end, timeout):
        calls.append(start)
        if len(calls) == 1:
            raise ConnectionResetError(10054, "connection reset by peer")
        return real(url, start, end, timeout)

    monkeypatch.setattr(remote, "_request", flaky)
    f = RangeFile(f"{base}/files/a.bin", len(data), block_size=4096, sleep=lambda s: None)
    assert f.read() == data
    assert f.retried == 1


def test_range_file_gives_up_after_retries(monkeypatch) -> None:
    from roi.datasets import remote

    def down(*args):
        raise ConnectionResetError("down")

    monkeypatch.setattr(remote, "_request", down)
    f = RangeFile("http://x/a", 100, retries=2, sleep=lambda s: None)
    with pytest.raises(ConnectionError, match="giving up"):
        f.read(10)


def test_range_file_seek_and_read_match_bytes() -> None:
    data = bytes(range(256)) * 50
    f = RangeFile("unused", len(data), block_size=1000)
    f._block = lambda i: data[i * 1000 : (i + 1) * 1000]  # no network
    f.seek(-300, io.SEEK_END)
    assert f.read() == data[-300:]
    f.seek(990)
    assert f.read(25) == data[990:1015]


# --- stores and index ------------------------------------------------------------------------


def test_index_classifies_good_and_defect_with_masks() -> None:
    keys = [
        "r/train/good/1.jpg",
        "r/test/good/2.jpg",
        "r/test/fraud/3.jpg",
        "r/test/fraud/4.jpg",  # no mask -> skipped
        "r/ground_truth/fraud/3_mask.png",
        "r/readme.txt",
    ]
    sources = {s.key: s for s in index_images(keys)}
    assert sources["r/train/good/1.jpg"].kind == GOOD
    assert sources["r/test/fraud/3.jpg"].kind == DEFECT
    assert sources["r/test/fraud/3.jpg"].mask_key == "r/ground_truth/fraud/3_mask.png"
    assert set(sources) == {"r/train/good/1.jpg", "r/test/good/2.jpg", "r/test/fraud/3.jpg"}


@pytest.mark.parametrize(
    ("image", "masks", "expected"),
    [
        ("r/test/defect/0007.jpg", ["r/ground_truth/defect/0007_mask.jpg"], "0007_mask.jpg"),
        ("r/test/defect/0007.jpg", ["r/ground_truth/defect/7.png"], "7.png"),
        (
            "r/test/defect/0007.jpg",
            ["r/ground_truth/defect/0007.jpg", "r/ground_truth/defect/0007_mask.png"],
            "0007_mask.png",
        ),
        ("r/test/defect/img_12.JPG", ["r/ground_truth/defect/012_mask.png"], "012_mask.png"),
        (  # the real MPI-PCB names: a JSON annotation and a JPEG mask per image
            "original_aligned/test/defect/IMG_0002.JPG.jpg",
            [
                "original_aligned/ground_truth/defect/IMG_0002.JPG.json",
                "original_aligned/ground_truth/defect/IMG_0002.JPG_mask2.jpg",
                "original_aligned/ground_truth/defect/IMG_0001.JPG_mask2.jpg",
                "original_aligned/ground_truth/defect/IMG_0001.JPG.json",
            ],
            "IMG_0002.JPG_mask2.jpg",
        ),
    ],
)
def test_index_matches_mask_naming_variants(image: str, masks: list[str], expected: str) -> None:
    others = ["r/ground_truth/defect/0008_mask.png", "r/ground_truth/other/0007_mask.png"]
    sources = [s for s in index_images([image, *masks, *others]) if s.key == image]
    (source,) = sources
    assert source.kind == DEFECT
    assert source.mask_key.endswith("/" + expected)


def test_read_mask_inverts_mpi_pcb_black_defect(tmp_path: Path) -> None:
    folder = tmp_path / "mpi"
    (folder / "ground_truth" / "fraud").mkdir(parents=True)
    source = np.full((40, 60), 255, np.uint8)
    source[10:20, 15:25] = 0  # black defect blob on a white background
    key = "ground_truth/fraud/000_mask.png"
    (folder / key).write_bytes(png(source))
    with ArchiveStore(folder) as store:
        decoded = store.read_mask(key)
    expected = np.zeros_like(source)
    expected[10:20, 15:25] = 255
    assert decoded.dtype == np.uint8
    assert set(np.unique(decoded).tolist()) <= {0, 255}
    assert np.array_equal(decoded, expected)


def test_zip_and_folder_stores_agree(archive: Path, tmp_path: Path) -> None:
    folder = tmp_path / "extracted"
    zipfile.ZipFile(archive).extractall(folder)
    with ArchiveStore(archive) as zipped, ArchiveStore(folder) as plain:
        assert zipped.keys() == plain.keys()
        assert not any("__MACOSX" in k for k in zipped.keys())
        key = "MPI/test/fraud/000.png"
        assert np.array_equal(zipped.read_image(key), plain.read_image(key))
        assert zipped.members()[key].crc32 == plain.members()[key].crc32


def test_cached_store_works_offline_and_checks_crc(archive: Path, tmp_path: Path) -> None:
    key = "MPI/train/good/000.png"
    with ArchiveStore(archive) as source:
        crc = {key: source.members()[key].crc32}
        online = CachedStore(tmp_path / "c", source=source, crc32=crc)
        data = online.read_bytes(key)
    offline = CachedStore(tmp_path / "c", crc32=crc)
    assert offline.read_bytes(key) == data and offline.hits == 1
    with pytest.raises(OfflineError):
        offline.read_bytes("MPI/train/good/001.png")
    with ArchiveStore(archive) as source:  # online: a corrupt cache entry is fetched again
        offline.path_for(key).write_bytes(b"corrupt")
        assert CachedStore(tmp_path / "c", source=source, crc32=crc).read_bytes(key) == data
    offline.path_for(key).write_bytes(b"corrupt")
    with pytest.raises(IntegrityError):
        offline.read_bytes(key)
    with pytest.raises(ValueError):
        offline.path_for("../escape.png")


# --- generator -------------------------------------------------------------------------------


@pytest.mark.parametrize("scenario", ["mild", "apparent", "occluded"])
@pytest.mark.parametrize("geometry", ["warped", "aligned"])
def test_make_pair_respects_mask_contract(scenario: str, geometry: str) -> None:
    img, mask = with_defect(1)
    rng = np.random.default_rng(3)
    sample = make_pair(board(2), img, mask, rng, scenario, size=SIZE, geometry=geometry)

    shape = (SIZE[1], SIZE[0])
    assert sample.reference.shape == sample.query.shape == (*shape, 3)
    validate_mask_pair(sample.change_mask, sample.valid_mask, shape)
    assert sample.has_change == bool(sample.change_mask.any())
    if geometry == "aligned" and scenario != "occluded":
        assert sample.valid_mask.all()
    json.dumps(sample.params)


def test_make_pair_is_deterministic() -> None:
    img, mask = with_defect(1)
    a = make_pair(board(2), img, mask, np.random.default_rng(7), "apparent", size=SIZE)
    b = make_pair(board(2), img, mask, np.random.default_rng(7), "apparent", size=SIZE)
    assert np.array_equal(a.query, b.query)
    assert np.array_equal(a.change_mask, b.change_mask)


def test_clean_pair_has_no_change() -> None:
    sample = make_pair(board(1), board(2), None, np.random.default_rng(0), "apparent", size=SIZE)
    assert not sample.has_change and not sample.change_mask.any()
    assert sample.category == "apparent_change"


def test_occluder_is_excluded_from_valid_mask() -> None:
    sample = make_pair(board(1), board(2), None, np.random.default_rng(0), "occluded", size=SIZE)
    assert sample.category == "limited_visibility"
    for x, y, w, h, gray in sample.params["occluders"]:
        assert not sample.valid_mask[y + 2 : y + h - 2, x + 2 : x + w - 2].any()
        patch = sample.query[y + 2 : y + h - 2, x + 2 : x + w - 2]
        assert ((patch == gray) | (patch == 0)).all()  # flat gray, or outside the frame


# --- manifest --------------------------------------------------------------------------------


def plan_sources() -> list[SourceImage]:
    goods = [SourceImage(f"good/{i}.jpg", GOOD, "good") for i in range(40)]
    defects = [SourceImage(f"fraud/{i}.jpg", DEFECT, "fraud", f"gt/{i}.png") for i in range(12)]
    return goods + defects


def test_plan_pairs_never_shares_a_photograph_between_splits() -> None:
    plans = plan_pairs(plan_sources(), n_clean=20, n_defect=20, val_fraction=0.3, seed=1)
    used = {CALIBRATION: set(), VALIDATION: set()}
    for p in plans:
        used[p.split] |= {p.reference, p.query}
    assert not used[CALIBRATION] & used[VALIDATION]
    assert sum(p.mask is not None for p in plans) == 20
    assert plans == plan_pairs(plan_sources(), n_clean=20, n_defect=20, val_fraction=0.3, seed=1)


def test_plan_pairs_skips_excluded_photographs() -> None:
    excluded = {f"good/{i}.jpg" for i in range(10)} | {"fraud/0.jpg"}
    plans = plan_pairs(
        plan_sources(), n_clean=10, n_defect=10, val_fraction=0.3, seed=1, excluded=excluded
    )
    assert not excluded & {k for p in plans for k in (p.reference, p.query)}


def test_validate_manifest_rejects_shared_photograph() -> None:
    pairs = [
        PairPlan("a", CALIBRATION, "g/1", "g/2", None, "mild", 1),
        PairPlan("b", VALIDATION, "g/2", "g/3", None, "mild", 2),
    ]
    with pytest.raises(ValueError, match="both splits"):
        validate_manifest(Manifest(source={}, seed=0, pairs=pairs))


def test_manifest_roundtrip_and_build(archive: Path, tmp_path: Path) -> None:
    with ArchiveStore(archive) as store:
        members = store.members()
        manifest = make_manifest(
            index_images(list(members)),
            members,
            source={"file": "x"},
            n_clean=4,
            n_defect=4,
            val_fraction=0.5,
            seed=3,
        )
        manifest.save(tmp_path / "m.json")
        loaded = Manifest.load(tmp_path / "m.json")
        assert loaded.pairs == manifest.pairs
        cached = CachedStore(tmp_path / "cache", source=store, crc32=loaded.crc32())
        build_dataset(cached, select_pairs(loaded), tmp_path / "out", size=SIZE, log=print)

    for split in (CALIBRATION, VALIDATION):
        inputs = tmp_path / "out" / split / "inputs.json"
        truth = json.loads((inputs.parent / "ground_truth.json").read_text())
        for pair, t in zip(load_pairs(inputs), truth, strict=True):
            assert pair.query.is_file() and pair.reference.is_file()
            change = cv2.imread(str(inputs.parent / t["change_mask"]), cv2.IMREAD_GRAYSCALE)
            valid = cv2.imread(str(inputs.parent / t["valid_mask"]), cv2.IMREAD_GRAYSCALE)
            validate_mask_pair(change, valid, (SIZE[1], SIZE[0]))
            assert t["has_change"] == bool(change.any())
            assert t["split"] == split


def test_similarity_separates_duplicates_from_other_photographs() -> None:
    base = board(1)
    rng = np.random.default_rng(5)
    other = np.clip(base.astype(int) + rng.normal(0, 40, base.shape), 0, 255).astype(np.uint8)
    other = np.roll(other, 25, axis=1)
    brighter = cv2.convertScaleAbs(base, alpha=1.3, beta=10)
    assert similarity(thumbnail(base), thumbnail(brighter)) > 0.9
    assert similarity(thumbnail(base), thumbnail(other)) < 0.5


# --- command line: the acceptance flow -------------------------------------------------------


def test_cli_online_then_offline_gives_same_digest(zenodo, archive: Path, tmp_path: Path, capsys):
    root, base = zenodo
    publish(root, base, "original_aligned.zip", archive.read_bytes())
    common = ["--cache", str(tmp_path / "cache"), "--record", "1", "--api-url", f"{base}/api"]
    manifest = tmp_path / "manifest.json"

    assert datasets_main([*common, "probe", "--sample", "2"]) == 0
    out = capsys.readouterr().out
    assert "206 Partial Content" in out and "roi.datasets 0.3.0" in out

    argv = [*common, "manifest", "--out", str(manifest), "--n-clean", "4", "--n-defect", "4"]
    assert datasets_main([*argv, "--no-overlap-check", "--val-fraction", "0.5"]) == 0

    build = [*common, "build", "--manifest", str(manifest), "--limit", "1", "--size", "256x176"]
    assert datasets_main([*build, "--out", str(tmp_path / "online")]) == 0
    online = capsys.readouterr().out
    assert datasets_main([*build, "--out", str(tmp_path / "offline"), "--offline"]) == 0
    offline = capsys.readouterr().out

    digest = (tmp_path / "online" / "digest.txt").read_text()
    assert digest == (tmp_path / "offline" / "digest.txt").read_text()
    assert "0 fetched" in offline and "[offline]" in offline and "fetched" in online

    # more pairs offline than were fetched -> clear error, no network
    assert datasets_main([*common, "build", "--manifest", str(manifest), "--offline"]) == 2
    assert "not cached" in capsys.readouterr().err


def test_cli_download_requires_explicit_full_flag(tmp_path: Path, capsys) -> None:
    assert datasets_main(["--cache", str(tmp_path), "download"]) == 2
    assert "--full" in capsys.readouterr().err
