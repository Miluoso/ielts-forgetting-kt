"""Download the Duolingo HLR traces from their canonical Harvard Dataverse record.

The Hugging Face copy used by early revisions is a third-party mirror and is
not the source of truth. This downloader queries the published Dataverse
version, verifies the depositor-provided file checksum, expands the original
CSV, and writes a local provenance manifest. Raw data and the manifest remain
under data/raw/ and are excluded from Git.

Before any Dataverse API request, the operator must read and accept the
Dataverse API Terms and General Terms and review the Privacy Policy and
Community Norms. Before downloading a file, the operator must also review the
dataset-specific "Terms" tab at the DOI page. The source code's MIT license
does not license the dataset.
"""

from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import os
import shutil
import sys
import urllib.error
import urllib.parse
import urllib.request
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
PERSISTENT_ID = "doi:10.7910/DVN/N8XJME"
DATAVERSE = "https://dataverse.harvard.edu"
VERSION = ":latest-published"
TARGET_CSV = "learning_traces.13m.csv"
MANIFEST_NAME = "duolingo_download_manifest.json"
DATAVERSE_API_TERMS_URL = "https://support.dataverse.harvard.edu/harvard-dataverse-api-terms-use"
DATAVERSE_GENERAL_TERMS_URL = "https://support.dataverse.harvard.edu/harvard-dataverse-general-terms-use"
DATAVERSE_PRIVACY_URL = "https://support.dataverse.harvard.edu/harvard-dataverse-privacy-policy"
DATAVERSE_COMMUNITY_NORMS_URL = "https://dataverse.org/best-practices/dataverse-community-norms"
CHUNK_SIZE = 1024 * 1024
USER_AGENT = "ielts-forgetting-kt/1.0 (research data provenance downloader)"


def _query_url(base: str, route: str, persistent_id: str, **extra: str) -> str:
    query = urllib.parse.urlencode({"persistentId": persistent_id, **extra})
    return f"{base.rstrip('/')}{route}?{query}"


def _read_json(url: str, *, timeout: int = 120) -> dict[str, Any]:
    request = urllib.request.Request(
        url,
        headers={"User-Agent": USER_AGENT, "Accept": "application/json"},
    )
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            payload = json.loads(response.read().decode("utf-8"))
    except (urllib.error.URLError, TimeoutError, json.JSONDecodeError) as exc:
        raise RuntimeError(f"Dataverse metadata request failed: {url}: {exc}") from exc
    if not isinstance(payload, dict) or payload.get("status") != "OK":
        raise RuntimeError(
            f"Dataverse returned a non-OK response for {url}: "
            f"{payload.get('message', payload) if isinstance(payload, dict) else payload}"
        )
    data = payload.get("data")
    if not isinstance(data, (dict, list)):
        raise RuntimeError(f"Unexpected Dataverse response shape for {url}")
    return data


def fetch_published_metadata(
    base: str = DATAVERSE,
    persistent_id: str = PERSISTENT_ID,
    version: str = VERSION,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Fetch the immutable published version metadata and its file list."""
    version_route = (
        "/api/datasets/:persistentId/versions/"
        + urllib.parse.quote(version, safe=":")
    )
    version_data = _read_json(_query_url(base, version_route, persistent_id))
    if not isinstance(version_data, dict):
        raise RuntimeError("Dataverse version metadata must be a JSON object")

    raw_files = version_data.get("files")
    if not isinstance(raw_files, list):
        files_route = (
            "/api/datasets/:persistentId/versions/"
            + urllib.parse.quote(version, safe=":")
            + "/files"
        )
        raw_files = _read_json(_query_url(base, files_route, persistent_id))

    if not isinstance(raw_files, list):
        raise RuntimeError("Dataverse did not return a file list")
    files = [entry for entry in raw_files if isinstance(entry, dict)]
    return version_data, files


def select_trace_file(files: list[dict[str, Any]]) -> dict[str, Any]:
    """Select the unique original Duolingo trace file; never guess among matches."""
    candidates: list[dict[str, Any]] = []
    for entry in files:
        data_file = entry.get("dataFile")
        if not isinstance(data_file, dict):
            continue
        filename = str(data_file.get("filename") or entry.get("label") or "")
        base_name = Path(filename).name.lower()
        if base_name in {
            "learning_traces.13m.csv.gz",
            "learning_traces.13m.csv",
        }:
            candidates.append(entry)

    if len(candidates) != 1:
        available = [
            str((entry.get("dataFile") or {}).get("filename") or entry.get("label") or "")
            for entry in files
        ]
        raise RuntimeError(
            "Expected exactly one learning_traces.13m.csv[.gz] file in the "
            f"published Dataverse version; found {len(candidates)}. "
            f"Files reported by Dataverse: {available}"
        )
    data_file = candidates[0].get("dataFile")
    if not isinstance(data_file, dict) or not isinstance(data_file.get("id"), int):
        raise RuntimeError("Dataverse trace file has no numeric dataFile.id")
    return candidates[0]


def checksum_spec(data_file: dict[str, Any]) -> tuple[str, str]:
    checksum = data_file.get("checksum")
    if isinstance(checksum, dict):
        algorithm = str(checksum.get("type") or "").replace("-", "").lower()
        expected = str(checksum.get("value") or "").lower()
    else:
        algorithm = "md5"
        expected = str(data_file.get("md5") or "").lower()

    if algorithm not in {"md5", "sha256"} or not expected:
        raise RuntimeError(
            "Dataverse did not provide a supported MD5/SHA-256 checksum. "
            "Refusing an unverifiable download."
        )
    return algorithm, expected


def _new_digest(algorithm: str):
    try:
        return hashlib.new(algorithm)
    except ValueError as exc:
        raise RuntimeError(f"Hash algorithm is unavailable: {algorithm}") from exc


def download_file(
    url: str,
    destination: Path,
    *,
    algorithm: str,
    expected_checksum: str,
    expected_size: int | None = None,
    timeout: int = 300,
) -> dict[str, Any]:
    """Stream a file to disk, calculate SHA-256 and verify the source checksum."""
    request = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    destination.parent.mkdir(parents=True, exist_ok=True)
    partial = destination.with_suffix(destination.suffix + ".part")
    remote_digest = _new_digest(algorithm)
    sha256 = hashlib.sha256()
    downloaded = 0

    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            with partial.open("wb") as output:
                while True:
                    chunk = response.read(CHUNK_SIZE)
                    if not chunk:
                        break
                    output.write(chunk)
                    remote_digest.update(chunk)
                    sha256.update(chunk)
                    downloaded += len(chunk)
                output.flush()
                os.fsync(output.fileno())

        actual_checksum = remote_digest.hexdigest().lower()
        if actual_checksum != expected_checksum.lower():
            raise RuntimeError(
                f"Dataverse checksum mismatch: expected {expected_checksum}, "
                f"received {actual_checksum}"
            )
        if expected_size is not None and expected_size > 0 and downloaded != expected_size:
            raise RuntimeError(
                f"Dataverse size mismatch: expected {expected_size} bytes, "
                f"received {downloaded}"
            )
        os.replace(partial, destination)
    except Exception:
        partial.unlink(missing_ok=True)
        raise

    return {
        "downloaded_bytes": downloaded,
        "source_checksum_algorithm": algorithm,
        "source_checksum_expected": expected_checksum.lower(),
        "source_checksum_actual": actual_checksum,
        "downloaded_sha256": sha256.hexdigest(),
    }


def extract_csv(source: Path, destination: Path) -> dict[str, Any]:
    """Expand a gzip CSV if necessary and hash the exact bytes consumed by preprocessing."""
    destination.parent.mkdir(parents=True, exist_ok=True)
    partial = destination.with_suffix(destination.suffix + ".part")
    sha256 = hashlib.sha256()
    written = 0

    try:
        with source.open("rb") as probe:
            is_gzip = probe.read(2) == b"\x1f\x8b"

        opener = gzip.open if is_gzip else open
        with opener(source, "rb") as input_file, partial.open("wb") as output:
            while True:
                chunk = input_file.read(CHUNK_SIZE)
                if not chunk:
                    break
                output.write(chunk)
                sha256.update(chunk)
                written += len(chunk)
            output.flush()
            os.fsync(output.fileno())
        if written == 0:
            raise RuntimeError("The extracted Duolingo CSV is empty")
        os.replace(partial, destination)
    except Exception:
        partial.unlink(missing_ok=True)
        raise

    return {
        "file_name": destination.name,
        "size_bytes": written,
        "sha256": sha256.hexdigest(),
        "source_was_gzip": is_gzip,
    }


def _terms_metadata(version_data: dict[str, Any]) -> dict[str, Any]:
    """Return only terms-related fields exposed by the Dataverse API."""
    keys = ("license", "termsOfUse", "termsOfAccess", "dataUseTerms")
    return {key: version_data[key] for key in keys if key in version_data}


def download_duolingo(
    *,
    base: str = DATAVERSE,
    persistent_id: str = PERSISTENT_ID,
    version: str = VERSION,
    confirm_dataverse_api_terms: bool = False,
    accept_dataset_terms: bool = False,
    force: bool = False,
    raw_dir: Path = RAW,
) -> dict[str, Any]:
    # Dataverse API Terms govern use of the metadata API as well as file access.
    # Never make a network request until the operator has explicitly confirmed
    # reading the API/general terms, privacy policy, and community norms.
    if accept_dataset_terms and version == VERSION:
        raise RuntimeError(
            "A real download must pin the numeric published Dataverse version whose "
            "dataset-specific Terms you reviewed; rerun with --version <numeric-version>."
        )

    if not confirm_dataverse_api_terms:
        print("Before requesting Dataverse metadata, read these current policies:")
        print(f"API Terms of Use: {DATAVERSE_API_TERMS_URL}")
        print(f"General Terms of Use: {DATAVERSE_GENERAL_TERMS_URL}")
        print(f"Privacy Policy: {DATAVERSE_PRIVACY_URL}")
        print(f"Community Norms: {DATAVERSE_COMMUNITY_NORMS_URL}")
        raise RuntimeError(
            "Dataverse API request not started. After you have read and accepted "
            "the API and General Terms, and reviewed the Privacy Policy and "
            "Community Norms, rerun with --confirm-dataverse-api-terms."
        )

    version_data, files = fetch_published_metadata(base, persistent_id, version)
    entry = select_trace_file(files)
    data_file = entry["dataFile"]
    algorithm, expected_checksum = checksum_spec(data_file)
    filename = Path(str(data_file.get("filename") or entry.get("label"))).name
    source_size = data_file.get("filesize")
    if isinstance(source_size, bool) or not isinstance(source_size, int):
        source_size = None

    print(f"Dataset DOI: {persistent_id}")
    print(f"Published version: {version_data.get('versionNumber', version)}")
    print(f"Source file: {filename} (id={data_file['id']})")
    print(f"Expected {algorithm.upper()}: {expected_checksum}")
    print(f"Dataset-specific terms exposed by API: {_terms_metadata(version_data) or 'not exposed'}")
    print(f"Review the Terms tab before download: https://dataverse.harvard.edu/dataset.xhtml?persistentId={urllib.parse.quote(persistent_id, safe='')}")
    if not accept_dataset_terms:
        raise RuntimeError(
            "Download not started. Read the dataset-specific Terms tab for the "
            "exact published version, then rerun with --accept-dataset-terms to "
            "confirm you have reviewed and accepted the terms applicable to your use."
        )

    raw_dir.mkdir(parents=True, exist_ok=True)
    compressed_path = raw_dir / filename
    csv_path = raw_dir / TARGET_CSV
    manifest_path = raw_dir / MANIFEST_NAME

    if not force and (compressed_path.exists() or csv_path.exists() or manifest_path.exists()):
        raise FileExistsError(
            "A previous download or manifest already exists. Verify it first, "
            "or rerun with --force to replace the local copy."
        )

    source_url = f"{base.rstrip('/')}/api/access/datafile/{data_file['id']}?format=original"
    download_info = download_file(
        source_url,
        compressed_path,
        algorithm=algorithm,
        expected_checksum=expected_checksum,
        expected_size=source_size,
    )
    extracted_info = extract_csv(compressed_path, csv_path)

    now = datetime.now(timezone.utc).isoformat()
    manifest = {
        "schema_version": 2,
        "source": {
            "provider": "Harvard Dataverse",
            "persistent_id": persistent_id,
            "record_url": f"https://dataverse.harvard.edu/dataset.xhtml?persistentId={urllib.parse.quote(persistent_id, safe='')}",
            "version_requested": version,
            "version_number": version_data.get("versionNumber"),
            "version_published_at": version_data.get("releaseTime"),
            "data_file_id": data_file["id"],
            "source_file_name": filename,
            "source_file_size_bytes": source_size,
            "source_file_checksum": {
                "algorithm": algorithm,
                "value": expected_checksum.lower(),
            },
            "terms_metadata_exposed_by_api": _terms_metadata(version_data),
        },
        "terms_review": {
            "dataverse_api": {
                "user_confirmed_review_before_metadata_request": True,
                "confirmation_flag": "--confirm-dataverse-api-terms",
                "confirmed_at_utc": now,
                "policies": {
                    "api_terms": DATAVERSE_API_TERMS_URL,
                    "general_terms": DATAVERSE_GENERAL_TERMS_URL,
                    "privacy_policy": DATAVERSE_PRIVACY_URL,
                    "community_norms": DATAVERSE_COMMUNITY_NORMS_URL,
                },
            },
            "dataset_specific": {
                "user_confirmed_review_before_download": True,
                "confirmation_flag": "--accept-dataset-terms",
                "record_url": f"https://dataverse.harvard.edu/dataset.xhtml?persistentId={urllib.parse.quote(persistent_id, safe='')}",
                "confirmed_at_utc": now,
            },
        },
        "download": {
            **download_info,
            "retrieved_at_utc": now,
            "source_url": source_url,
        },
        "preprocessing_input": extracted_info,
    }

    manifest_tmp = manifest_path.with_suffix(manifest_path.suffix + ".part")
    manifest_tmp.write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    os.replace(manifest_tmp, manifest_path)

    print(f"[verified] source {algorithm.upper()} checksum matched")
    print(f"[saved] {csv_path} ({extracted_info['size_bytes']:,} bytes)")
    print(f"[saved] {manifest_path}")
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Download the original Duolingo HLR traces from Harvard Dataverse."
    )
    parser.add_argument(
        "--version",
        default=VERSION,
        help="Dataverse version (default: :latest-published; pin a numeric version for strict replication)",
    )
    parser.add_argument(
        "--dataverse",
        default=DATAVERSE,
        help="Dataverse server URL (default: https://dataverse.harvard.edu)",
    )
    parser.add_argument(
        "--confirm-dataverse-api-terms",
        action="store_true",
        help=(
            "Confirm you have read and accepted Dataverse API/General Terms and "
            "reviewed the Privacy Policy and Community Norms"
        ),
    )
    parser.add_argument(
        "--accept-dataset-terms",
        action="store_true",
        help="Confirm that you have read and accepted the DOI record's dataset-specific Terms tab",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Replace an existing local download, CSV, and provenance manifest",
    )
    args = parser.parse_args()

    try:
        download_duolingo(
            base=args.dataverse,
            version=args.version,
            confirm_dataverse_api_terms=args.confirm_dataverse_api_terms,
            accept_dataset_terms=args.accept_dataset_terms,
            force=args.force,
        )
    except (RuntimeError, OSError, urllib.error.URLError) as exc:
        sys.exit(f"[error] {exc}")


if __name__ == "__main__":
    main()
