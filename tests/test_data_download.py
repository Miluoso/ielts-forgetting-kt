from __future__ import annotations

import gzip
import hashlib
import importlib.util
import io
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location(
    "duolingo_download", ROOT / "scripts" / "00_download.py"
)
download = importlib.util.module_from_spec(SPEC)
assert SPEC.loader is not None
SPEC.loader.exec_module(download)


class FakeResponse(io.BytesIO):
    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, traceback):
        self.close()


class DataDownloadTests(unittest.TestCase):
    def test_selects_exactly_one_original_trace_file(self):
        files = [
            {"label": "README.txt", "dataFile": {"id": 1, "filename": "README.txt"}},
            {
                "label": "learning_traces.13m.csv.gz",
                "dataFile": {"id": 2, "filename": "learning_traces.13m.csv.gz"},
            },
        ]
        selected = download.select_trace_file(files)
        self.assertEqual(selected["dataFile"]["id"], 2)

    def test_ambiguous_or_missing_trace_files_are_rejected(self):
        one = {
            "label": "learning_traces.13m.csv.gz",
            "dataFile": {"id": 2, "filename": "learning_traces.13m.csv.gz"},
        }
        with self.assertRaisesRegex(RuntimeError, "exactly one"):
            download.select_trace_file([])
        with self.assertRaisesRegex(RuntimeError, "exactly one"):
            download.select_trace_file([one, dict(one)])

    def test_checksum_spec_supports_dataverse_checksum_metadata(self):
        self.assertEqual(
            download.checksum_spec(
                {"checksum": {"type": "MD5", "value": "a" * 32}}
            ),
            ("md5", "a" * 32),
        )
        with self.assertRaisesRegex(RuntimeError, "checksum"):
            download.checksum_spec({"filename": "traces.csv"})

    def test_download_stream_verifies_checksum_and_size(self):
        data = b"small research fixture"
        digest = hashlib.sha256(data).hexdigest()
        with tempfile.TemporaryDirectory() as temporary:
            target = Path(temporary) / "download.bin"
            with patch.object(
                download.urllib.request, "urlopen", return_value=FakeResponse(data)
            ):
                result = download.download_file(
                    "https://dataverse.example/datafile/1",
                    target,
                    algorithm="sha256",
                    expected_checksum=digest,
                    expected_size=len(data),
                )
            self.assertEqual(target.read_bytes(), data)
            self.assertEqual(result["downloaded_sha256"], digest)
            self.assertEqual(result["downloaded_bytes"], len(data))

    def test_checksum_mismatch_does_not_leave_a_partial_file(self):
        data = b"wrong bytes"
        with tempfile.TemporaryDirectory() as temporary:
            target = Path(temporary) / "download.bin"
            with patch.object(
                download.urllib.request, "urlopen", return_value=FakeResponse(data)
            ):
                with self.assertRaisesRegex(RuntimeError, "checksum mismatch"):
                    download.download_file(
                        "https://dataverse.example/datafile/1",
                        target,
                        algorithm="md5",
                        expected_checksum="0" * 32,
                    )
            self.assertFalse(target.exists())
            self.assertFalse(target.with_suffix(".bin.part").exists())

    def test_gzip_source_is_expanded_and_hashed_for_preprocessing(self):
        csv_bytes = b"user_id,item_id,p_recall\nu1,i1,1.0\n"
        compressed = gzip.compress(csv_bytes)
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            source = root / "learning_traces.13m.csv.gz"
            target = root / "learning_traces.13m.csv"
            source.write_bytes(compressed)
            result = download.extract_csv(source, target)
            self.assertEqual(target.read_bytes(), csv_bytes)
            self.assertTrue(result["source_was_gzip"])
            self.assertEqual(result["size_bytes"], len(csv_bytes))
            self.assertEqual(result["sha256"], hashlib.sha256(csv_bytes).hexdigest())

    def test_api_terms_confirmation_is_required_before_metadata_request(self):
        with patch.object(
            download,
            "fetch_published_metadata",
            side_effect=AssertionError("metadata API must not be called before confirmation"),
        ):
            with self.assertRaisesRegex(RuntimeError, "Dataverse API request not started"):
                download.download_duolingo()
        with patch.object(
            download,
            "fetch_published_metadata",
            side_effect=AssertionError("metadata API must not be called before confirmation"),
        ):
            with self.assertRaisesRegex(RuntimeError, "Dataverse API request not started"):
                download.download_duolingo(confirm_dataverse_api_terms=False)

    def test_dataset_terms_confirmation_requires_pinned_numeric_version(self):
        with patch.object(
            download,
            "fetch_published_metadata",
            side_effect=AssertionError("metadata must not be fetched for an unpinned download"),
        ):
            with self.assertRaisesRegex(RuntimeError, "pin the numeric published Dataverse version"):
                download.download_duolingo(
                    confirm_dataverse_api_terms=True,
                    accept_dataset_terms=True,
                )

    def test_download_requires_explicit_dataset_terms_confirmation(self):
        version = {
            "versionNumber": "1.0",
            "files": [{
                "label": "learning_traces.13m.csv.gz",
                "dataFile": {
                    "id": 11,
                    "filename": "learning_traces.13m.csv.gz",
                    "filesize": 1,
                    "checksum": {"type": "MD5", "value": "0" * 32},
                },
            }],
        }
        with tempfile.TemporaryDirectory() as temporary:
            with patch.object(download, "fetch_published_metadata", return_value=(version, version["files"])):
                with self.assertRaisesRegex(RuntimeError, "Read the dataset-specific Terms"):
                    download.download_duolingo(
                        confirm_dataverse_api_terms=True,
                        raw_dir=Path(temporary),
                    )
            self.assertEqual(list(Path(temporary).iterdir()), [])

    def test_end_to_end_download_writes_a_provenance_manifest(self):
        csv_bytes = b"user_id,item_id,p_recall\nu1,i1,1.0\n"
        compressed = gzip.compress(csv_bytes)
        source_md5 = hashlib.md5(compressed).hexdigest()
        version = {
            "versionNumber": "1.0",
            "releaseTime": "2017-01-01T00:00:00Z",
            "license": "dataset-specific terms to be reviewed",
        }
        files = [{
            "label": "learning_traces.13m.csv.gz",
            "dataFile": {
                "id": 11,
                "filename": "learning_traces.13m.csv.gz",
                "filesize": len(compressed),
                "checksum": {"type": "MD5", "value": source_md5},
            },
        }]
        with tempfile.TemporaryDirectory() as temporary:
            with (
                patch.object(download, "fetch_published_metadata", return_value=(version, files)),
                patch.object(
                    download.urllib.request, "urlopen", return_value=FakeResponse(compressed)
                ),
            ):
                manifest = download.download_duolingo(
                    version="1.0",
                    confirm_dataverse_api_terms=True,
                    accept_dataset_terms=True,
                    raw_dir=Path(temporary),
                )
            csv_path = Path(temporary) / "learning_traces.13m.csv"
            manifest_path = Path(temporary) / download.MANIFEST_NAME
            self.assertEqual(csv_path.read_bytes(), csv_bytes)
            self.assertTrue(manifest_path.is_file())
            stored = json.loads(manifest_path.read_text(encoding="utf-8"))
            self.assertEqual(stored["source"]["persistent_id"], download.PERSISTENT_ID)
            self.assertEqual(stored["source"]["version_number"], "1.0")
            self.assertTrue(
                stored["terms_review"]["dataverse_api"]["user_confirmed_review_before_metadata_request"]
            )
            self.assertTrue(
                stored["terms_review"]["dataset_specific"]["user_confirmed_review_before_download"]
            )
            self.assertEqual(
                stored["preprocessing_input"]["sha256"],
                hashlib.sha256(csv_bytes).hexdigest(),
            )
            self.assertEqual(manifest["download"]["source_checksum_actual"], source_md5)


if __name__ == "__main__":
    unittest.main()
