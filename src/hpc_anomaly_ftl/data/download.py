"""Download one rack of the M100 time-aggregated dataset from Zenodo and extract it.

Dataset: "M100 dataset: time-aggregated data for anomaly detection", Zenodo record 7541722
(DOI 10.5281/zenodo.7541722), CC BY 4.0. One tarball per rack, one Parquet file per node.

Usage:
    python -m hpc_anomaly_ftl.data.download --rack 0 --out data/raw
"""

import argparse
import hashlib
import json
import tarfile
import urllib.request
from pathlib import Path

RECORD_ID = 7541722
API_URL = f"https://zenodo.org/api/records/{RECORD_ID}"


def md5sum(path: Path, chunk_size: int = 1 << 20) -> str:
    h = hashlib.md5()
    with path.open("rb") as f:
        while chunk := f.read(chunk_size):
            h.update(chunk)
    return h.hexdigest()


def rack_file_info(rack: int) -> tuple[str, str]:
    """Download URL and expected MD5 of a rack's tarball, from the Zenodo API."""
    with urllib.request.urlopen(API_URL, timeout=60) as resp:
        record = json.load(resp)
    for f in record["files"]:
        if f["key"] == f"{rack}.tar":
            return f["links"]["self"], f["checksum"].removeprefix("md5:")
    raise ValueError(f"Rack {rack} not found in Zenodo record {RECORD_ID}")


def download_rack(rack: int, out_dir: Path) -> Path:
    """Download `<rack>.tar` into `out_dir` and verify its MD5. Skips if already valid."""
    url, expected_md5 = rack_file_info(rack)
    out_dir.mkdir(parents=True, exist_ok=True)
    target = out_dir / f"{rack}.tar"
    if target.exists() and md5sum(target) == expected_md5:
        return target
    partial = target.with_suffix(".tar.part")
    urllib.request.urlretrieve(url, partial)
    actual_md5 = md5sum(partial)
    if actual_md5 != expected_md5:
        partial.unlink()
        raise OSError(f"MD5 mismatch for rack {rack}: {actual_md5} != {expected_md5}")
    partial.replace(target)
    return target


def extract_rack(tar_path: Path, out_dir: Path) -> list[Path]:
    """Extract the node Parquet files of a rack tarball into `out_dir`.

    The archive is untrusted input: only regular files with a flat name ending in
    `.parquet` are accepted (no directories, links, absolute paths or `..`).
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    with tarfile.open(tar_path) as tar:
        members = tar.getmembers()
        bad = [m.name for m in members if not _is_safe_parquet(m)]
        if bad:
            raise ValueError(f"Unexpected entries in {tar_path.name}: {bad}")
        tar.extractall(out_dir, members=members)
    return sorted(out_dir / m.name for m in members)


def _is_safe_parquet(member: tarfile.TarInfo) -> bool:
    name = member.name
    return member.isfile() and name.endswith(".parquet") and "/" not in name and ".." not in name


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--rack", type=int, required=True)
    parser.add_argument("--out", type=Path, default=Path("data/raw"))
    args = parser.parse_args()
    tar_path = download_rack(args.rack, args.out)
    files = extract_rack(tar_path, args.out / f"rack{args.rack}")
    print(f"Rack {args.rack}: {len(files)} node files in {args.out / f'rack{args.rack}'}")


if __name__ == "__main__":
    main()
