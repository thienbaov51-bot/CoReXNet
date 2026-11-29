"""Build the seven-dataset prepared data release from pinned public sources."""
from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path
import urllib.request
import zipfile

import numpy as np

LEGACY_URL = "https://github.com/thienbaov51-bot/CoReXNet/releases/download/data-v1.0.0/CoReXNet_preprocessed_data_v1.zip"
LEGACY_SHA256 = "c5406d886a575bed7258c57137065190b72d20aadaffe333fc6116079cf80d3c"
LEGACY_BYTES = 151762720
RAW_URL = "https://raw.githubusercontent.com/guoshnBJTU/ASTGNN/9c2e19b98c4cedf1f35214d8789685b6381b3aad/data/PEMS07/PEMS07.npz"
RAW_SHA256 = "a07887e610aa986276209bc9384d14ed7858fdcad1ded67f53dca19eb828600b"
RAW_BYTES = 43705518
PEMS07_SHA256 = "042e58b6185afa912a9a4ccfc2fdacb787255d5a37d9fad8429b79f78b60627f"
PEMS07_BYTES = 119595495
EXPECTED_ARCHIVE_SHA256 = "74efbc72b231e080940a3b567e0718a8069e17a7adbb586a9851613a09ad276a"
ARCHIVE_NAME = "CoReXNet_preprocessed_data_v1_1.zip"
OLD_DATASETS = ("Electricity", "PEMS03", "PEMS04", "PEMS08", "Solar", "AEMO5")
DATASETS = OLD_DATASETS + ("PEMS07",)
HORIZONS = (96, 192, 336, 720)
NORMALIZATION = "Channelwise TRAIN-only population mean and standard deviation accumulated in float64 and cast to float32"
ARRAY_PINS = {
    "data": "d66d1a7a3734a5818171a3dd769b39bddcd4f107cdf7e2614db48c491708b3a9",
    "normalized_data": "1d29bc3b0b83cd3b75d9e76694039447d803b8c73f195d5fba724015c05c1464",
    "scaler_mean": "ce30bdb6a97ffe325e1d700edd3b4a6a5f3b32e1c2479bdddebc6cdbb5223147",
    "scaler_std": "954c9a404d353449e2148812719bf8a6a1e153ec08a6e0e8bab25dbd09d830a5",
    "train_origins_h96": "a5ec1d8d0485c9815c947a17d3107003860478030566c1b1d617e2e0554f18a3",
    "validation_origins_h96": "b10a7314f5179accb282d672472a8c18dda3d1add71326c4b9755802c42ccdd1",
    "test_origins_h96": "819122187d26762cdc7b7c65aa3fea5358ed8270b0c8994b6a1ce0dc20835a31",
    "train_origins_h192": "efab4f169ccf5d5682a3f2c06bcf623b6e26bf82100a302e3cdca826b90ea9c2",
    "validation_origins_h192": "a6d0a8315c4696a04f253aaadcefcea5bcfba45f5913f1e2dfe268b808203c61",
    "test_origins_h192": "2126dfd001c1991b3eb09b930a6935ec0d302a4d931dca99c5f7b448b187f3e7",
    "train_origins_h336": "bc3ecaa2f072088168e363cb13c419f79e28dc033e032eca8977fbf4b0c3d365",
    "validation_origins_h336": "bd4d22ec5eb68d6cb79adc19874b7e540ed06c9802acb50614b2ac89b90938db",
    "test_origins_h336": "4b859ee06f96f307d852fd4c2acec3175d0647d02c353ea25c7f6d8908b7c357",
    "train_origins_h720": "7399348ab6fc94555e0c449701150f0385ce3584fcd5f636c94dacd712d11225",
    "validation_origins_h720": "c920bc4ba363354a86283638deec0b053c20edc1751ba93821710b99a26b87d7",
    "test_origins_h720": "8eee55e3de87898d1af1c9b872ff9b25b6c03a5709af9d4a9e451c3c406c0101",
}


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def array_sha256(array):
    return hashlib.sha256(array.tobytes(order="C")).hexdigest()


def encoded(value):
    return (json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n").encode("utf-8")


def write_identical_or_new(path, data):
    path = Path(path)
    if path.exists():
        if not path.is_file() or path.read_bytes() != data:
            raise FileExistsError(f"Existing output differs: {path}")
    else:
        with path.open("xb") as stream:
            stream.write(data)


def download(url, path, expected_sha, expected_bytes):
    path = Path(path)
    if not path.exists():
        request = urllib.request.Request(url, headers={"User-Agent": "CoReXNet-prepared-data/1.1"})
        temporary = path.with_name(path.name + ".part")
        with urllib.request.urlopen(request, timeout=180) as response, temporary.open("xb") as target:
            count = 0
            for block in iter(lambda: response.read(1 << 20), b""):
                count += len(block)
                if count > expected_bytes:
                    raise ValueError("Public source exceeds its pinned size")
                target.write(block)
        temporary.replace(path)
    if path.stat().st_size != expected_bytes or sha256(path) != expected_sha:
        raise ValueError("Public source SHA256 or size mismatch")
    return path


def legacy_members(archive_path, output):
    expected = {name + suffix for name in OLD_DATASETS for suffix in (".npz", ".metadata.json")}
    full_members = expected | {"DATA_MANIFEST.json", "data_manifest.json", "README.txt", "SHA256SUMS"}
    with zipfile.ZipFile(archive_path) as archive:
        if len(archive.infolist()) != 16 or set(archive.namelist()) != full_members or archive.testzip() is not None:
            raise ValueError("Pinned six-dataset archive member or CRC mismatch")
        if archive.read("DATA_MANIFEST.json") != archive.read("data_manifest.json"):
            raise ValueError("Public manifest aliases differ")
        checksums = {}
        for line in archive.read("SHA256SUMS").decode("utf-8-sig").splitlines():
            if line.strip():
                digest, name = line.split(None, 1)
                name = name.lstrip("*")
                if name in checksums:
                    raise ValueError("Duplicate public source checksum")
                checksums[name] = digest
        if set(checksums) != full_members - {"SHA256SUMS"}:
            raise ValueError("Public source checksum boundary mismatch")
        for name, digest in checksums.items():
            if hashlib.sha256(archive.read(name)).hexdigest() != digest:
                raise ValueError("Public source member SHA256 mismatch: " + name)
        preserved = {}
        for name in sorted(expected):
            raw = archive.read(name)
            write_identical_or_new(output / name, raw)
            preserved[name] = {"bytes": len(raw), "sha256": hashlib.sha256(raw).hexdigest()}
        manifest = json.loads(archive.read("DATA_MANIFEST.json"))
    return manifest, preserved


def force_npz_platform_zero(path):
    raw = bytearray(path.read_bytes())
    with zipfile.ZipFile(path) as archive:
        offset = archive.start_dir
        for _ in archive.infolist():
            if raw[offset:offset + 4] != b"PK\x01\x02":
                raise ValueError("Invalid NPZ central directory")
            raw[offset + 5] = 0
            lengths = [int.from_bytes(raw[offset + i:offset + i + 2], "little") for i in (28, 30, 32)]
            offset += 46 + sum(lengths)
    path.write_bytes(raw)


def prepare_pems07(raw_path, target):
    with zipfile.ZipFile(raw_path) as archive:
        if archive.testzip() is not None:
            raise ValueError("PEMS07 source CRC mismatch")
    with np.load(raw_path, allow_pickle=False) as source:
        if source.files != ["data"]:
            raise ValueError("PEMS07 source keys differ")
        original = source["data"]
        if original.shape != (28224, 883, 1) or original.dtype != np.float64:
            raise ValueError("PEMS07 source dimensions or dtype differ")
        panel = original[:, :, 0]
        panel = np.ascontiguousarray(panel, dtype=np.float32)
    if not np.isfinite(panel).all():
        raise ValueError("PEMS07 source contains nonfinite values")
    total, channels = panel.shape
    bounds = np.asarray([math.floor(.6 * total), math.floor(.8 * total), total], dtype=np.int64)
    if bounds.tolist() != [16934, 22579, 28224]:
        raise ValueError("PEMS07 chronological boundaries differ")
    mean = panel[:int(bounds[0])].mean(axis=0, dtype=np.float64).astype(np.float32)
    std = panel[:int(bounds[0])].std(axis=0, dtype=np.float64).astype(np.float32)
    std[std < 1e-6] = 1.
    normalized = (panel - mean) / std
    payload = {"data": panel, "normalized_data": normalized, "scaler_mean": mean, "scaler_std": std, "split_counts": bounds}
    origins = {}
    for horizon in HORIZONS:
        origins[str(horizon)] = {}
        for split, start, end in [("train", 96, int(bounds[0])), ("validation", int(bounds[0]), int(bounds[1])), ("test", int(bounds[1]), total)]:
            indexes = np.arange(start, end - horizon + 1, dtype=np.int64)
            payload[f"{split}_origins_h{horizon}"] = indexes
            origins[str(horizon)][split] = {"count": len(indexes), "first": int(indexes[0]), "last": int(indexes[-1]), "sha256": array_sha256(indexes)}
    for key, digest in ARRAY_PINS.items():
        if array_sha256(payload[key]) != digest:
            raise ValueError("PEMS07 frozen numerical pin differs: " + key)
    if target.exists():
        if sha256(target) != PEMS07_SHA256 or target.stat().st_size != PEMS07_BYTES:
            raise FileExistsError("Existing PEMS07 output differs")
    else:
        np.savez_compressed(target, **payload)
        force_npz_platform_zero(target)
    if sha256(target) != PEMS07_SHA256 or target.stat().st_size != PEMS07_BYTES:
        raise ValueError("PEMS07 prepared NPZ container differs from its frozen pin")
    with np.load(target, allow_pickle=False) as prepared:
        if prepared.files != list(payload):
            raise ValueError("PEMS07 prepared key order differs")
        for key, value in payload.items():
            if prepared[key].dtype != value.dtype or prepared[key].shape != value.shape or prepared[key].tobytes(order="C") != value.tobytes(order="C"):
                raise ValueError("PEMS07 prepared round-trip differs: " + key)
    return {
        "dataset": "PEMS07", "shape": [total, channels], "bounds": bounds.tolist(), "dtype": "float32",
        "raw_source_sha256": RAW_SHA256, "raw_array_sha256": array_sha256(panel), "normalized_array_sha256": array_sha256(normalized),
        "scaler_mean_sha256": array_sha256(mean), "scaler_std_sha256": array_sha256(std),
        "file": "PEMS07.npz", "sha256": PEMS07_SHA256, "bytes": PEMS07_BYTES, "array_keys": list(payload), "origin_metadata": origins,
        "source_url": RAW_URL, "source_commit": "9c2e19b98c4cedf1f35214d8789685b6381b3aad", "raw_bytes": RAW_BYTES,
        "raw_shape": [28224, 883, 1], "raw_dtype": "float64", "selected_feature": 0, "frequency_minutes": 5,
        "normalization": NORMALIZATION, "zero_values": "All original zeros preserved", "imputation": "none",
    }


def inspect_arrays(path, row):
    records = {}
    with np.load(path, allow_pickle=False) as archive:
        if archive.files != row["array_keys"]:
            raise ValueError("Prepared array key order mismatch: " + row["dataset"])
        for key in archive.files:
            array = archive[key]
            records[key] = {"shape": list(array.shape), "dtype": str(array.dtype), "sha256": array_sha256(array)}
        bounds = archive["split_counts"]
        if bounds.tolist() != row["bounds"]:
            raise ValueError("Prepared chronological boundaries mismatch")
    for key, field in [("data", "raw_array_sha256"), ("normalized_data", "normalized_array_sha256"), ("scaler_mean", "scaler_mean_sha256"), ("scaler_std", "scaler_std_sha256")]:
        if records[key]["sha256"] != row[field]:
            raise ValueError("Prepared numerical pin mismatch: " + key)
    for horizon in HORIZONS:
        for split in ("train", "validation", "test"):
            key = f"{split}_origins_h{horizon}"
            if records[key]["sha256"] != row["origin_metadata"][str(horizon)][split]["sha256"]:
                raise ValueError("Prepared origin pin mismatch: " + key)
    return records


def build(output, legacy_path=None, raw_path=None):
    if np.__version__ != "1.26.4":
        raise RuntimeError("Build with numpy==1.26.4")
    output.mkdir(parents=True, exist_ok=True)
    cache, prepared = output / "downloads", output / "processed"
    cache.mkdir(exist_ok=True)
    prepared.mkdir(exist_ok=True)
    legacy_path = download(LEGACY_URL, legacy_path or cache / "CoReXNet_preprocessed_data_v1.public.zip", LEGACY_SHA256, LEGACY_BYTES)
    raw_path = download(RAW_URL, raw_path or cache / "PEMS07.raw.npz", RAW_SHA256, RAW_BYTES)
    old_manifest, preserved = legacy_members(legacy_path, prepared)
    pems = prepare_pems07(raw_path, prepared / "PEMS07.npz")
    write_identical_or_new(prepared / "PEMS07.metadata.json", encoded(pems))
    compact_fields = ("dataset", "shape", "bounds", "dtype", "raw_source_sha256", "raw_array_sha256", "normalized_array_sha256", "scaler_mean_sha256", "scaler_std_sha256", "file", "sha256", "bytes", "array_keys", "origin_metadata", "source_url")
    datasets, array_audit = {}, {}
    for name in DATASETS:
        original = pems if name == "PEMS07" else old_manifest["datasets"][name]
        row = {key: original[key] for key in compact_fields}
        if sha256(prepared / row["file"]) != row["sha256"] or (prepared / row["file"]).stat().st_size != row["bytes"]:
            raise ValueError("Prepared file SHA256 differs: " + name)
        arrays = inspect_arrays(prepared / row["file"], row)
        row["split_counts_sha256"] = arrays["split_counts"]["sha256"]
        row["metadata_file"] = name + ".metadata.json"
        row["metadata_sha256"] = sha256(prepared / row["metadata_file"])
        datasets[name], array_audit[name] = row, arrays
    manifest = {"status": "COMPLETE_PREPROCESSED_DATA_VERIFIED", "datasets": datasets, "normalization": NORMALIZATION,
                "length": 96, "horizons": list(HORIZONS), "window_definition": "x=normalized_data[o-96:o]; y=normalized_data[o:o+H]", "stride": 1}
    manifest_bytes = encoded(manifest)
    write_identical_or_new(prepared / "DATA_MANIFEST.json", manifest_bytes)
    readme = ("CoReXNet prepared forecasting data\n\nSeven datasets with complete numerical arrays, TRAIN scalers and chronological origins.\nHistory length: 96\nForecast horizons: 96, 192, 336, 720\nMetrics: all-element MSE and MAE in TRAIN-standardized units.\nDataset source URLs, SHA256 checksums and split boundaries: DATA_MANIFEST.json\n").encode("utf-8")
    write_identical_or_new(prepared / "README.txt", readme)
    members = {name + suffix: prepared / (name + suffix) for name in DATASETS for suffix in (".npz", ".metadata.json")}
    members.update({"DATA_MANIFEST.json": prepared / "DATA_MANIFEST.json", "data_manifest.json": prepared / "DATA_MANIFEST.json", "README.txt": prepared / "README.txt"})
    sums = "".join(sha256(path) + "  " + name + "\n" for name, path in members.items()).encode("ascii")
    write_identical_or_new(prepared / "SHA256SUMS", sums)
    members["SHA256SUMS"] = prepared / "SHA256SUMS"
    target = output / ARCHIVE_NAME
    temporary = output / (ARCHIVE_NAME + ".building")
    with zipfile.ZipFile(temporary, "x", compression=zipfile.ZIP_STORED, allowZip64=True) as archive:
        for name, path in members.items():
            info = zipfile.ZipInfo(name, date_time=(1980, 1, 1, 0, 0, 0))
            info.create_system = 0
            info.external_attr = 0o600 << 16
            info.compress_type = zipfile.ZIP_STORED
            archive.writestr(info, path.read_bytes())
    digest = sha256(temporary)
    if EXPECTED_ARCHIVE_SHA256 and digest != EXPECTED_ARCHIVE_SHA256:
        raise ValueError("Complete seven-dataset archive SHA256 differs")
    if target.exists():
        if sha256(target) != digest:
            raise FileExistsError("Existing complete archive differs")
        temporary.unlink()
    else:
        temporary.replace(target)
    checks = []
    with zipfile.ZipFile(target) as archive:
        if archive.namelist() != list(members) or len(archive.infolist()) != 18 or archive.testzip() is not None:
            raise ValueError("Complete seven-dataset ZIP member or CRC mismatch")
        for info in archive.infolist():
            raw = archive.read(info)
            if hashlib.sha256(raw).hexdigest() != sha256(members[info.filename]):
                raise ValueError("Complete ZIP member SHA mismatch")
            checks.append({"name": info.filename, "bytes": len(raw), "sha256": hashlib.sha256(raw).hexdigest(), "crc32": f"{info.CRC:08x}"})
    write_identical_or_new(output / (ARCHIVE_NAME + ".sha256"), (digest + "  " + ARCHIVE_NAME + "\n").encode("ascii"))
    audit = {"status": "PASS_SEVEN_DATASET_RELEASE", "archive": ARCHIVE_NAME, "archive_sha256": digest, "archive_bytes": target.stat().st_size,
             "member_count": len(checks), "members": checks, "original_six_npz_and_metadata_bytes_preserved": preserved,
             "source_archive_sha256": LEGACY_SHA256, "pems07_raw_sha256": RAW_SHA256, "pems07_npz_sha256": PEMS07_SHA256,
             "numpy": np.__version__, "array_audit": array_audit, "case_manifest_aliases_identical": True, "all_crc_and_member_sha256_verified": True}
    write_identical_or_new(output / "RELEASE_BUILD_AUDIT.json", encoded(audit))
    return audit


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=Path("data_release"))
    parser.add_argument("--legacy-archive", type=Path)
    parser.add_argument("--raw-source", type=Path)
    args = parser.parse_args()
    audit = build(args.output_dir.resolve(), args.legacy_archive, args.raw_source)
    print(json.dumps({key: audit[key] for key in ("status", "archive", "archive_sha256", "archive_bytes", "member_count")}, indent=2))


if __name__ == "__main__":
    main()
