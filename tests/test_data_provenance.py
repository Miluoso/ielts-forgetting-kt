from __future__ import annotations

import hashlib
import json
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from research_protocol import file_manifest, verify_download_manifest, verify_preprocessed_source


class DownloadProvenanceTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        self.raw_path = self.root / "learning_traces.13m.csv"
        self.manifest_path = self.root / "duolingo_download_manifest.json"
        self.raw_bytes = b"synthetic,duolingo,trace\n1,2,3\n"
        self.raw_path.write_bytes(self.raw_bytes)
        self.archive_bytes = b"synthetic-gzip-archive"
        self.archive_path = self.root / "learning_traces.13m.csv.gz"
        self.archive_path.write_bytes(self.archive_bytes)
        archive_checksum = hashlib.md5(self.archive_bytes).hexdigest()
        raw_sha = hashlib.sha256(self.raw_bytes).hexdigest()
        self.payload = {
            "schema_version": 2,
            "source": {
                "persistent_id": "doi:10.7910/DVN/N8XJME",
                "version_number": 3,
                "source_file_name": "learning_traces.13m.csv.gz",
                "source_file_size_bytes": len(self.archive_bytes),
                "source_file_checksum": {
                    "algorithm": "md5",
                    "value": archive_checksum,
                },
            },
            "terms_review": {
                "dataverse_api": {
                    "user_confirmed_review_before_metadata_request": True,
                    "confirmation_flag": "--confirm-dataverse-api-terms",
                    "confirmed_at_utc": "2026-12-17T00:00:00+00:00",
                },
                "dataset_specific": {
                    "user_confirmed_review_before_download": True,
                    "confirmation_flag": "--accept-dataset-terms",
                    "confirmed_at_utc": "2026-12-17T00:00:00+00:00",
                },
            },
            "download": {
                "downloaded_bytes": len(self.archive_bytes),
                "source_checksum_algorithm": "md5",
                "source_checksum_expected": archive_checksum,
                "source_checksum_actual": archive_checksum,
                "downloaded_sha256": hashlib.sha256(self.archive_bytes).hexdigest(),
            },
            "preprocessing_input": {
                "file_name": self.raw_path.name,
                "size_bytes": len(self.raw_bytes),
                "sha256": raw_sha,
                "source_was_gzip": True,
            },
        }
        self._write_manifest()

    def tearDown(self):
        self.temp.cleanup()

    def _write_manifest(self):
        self.manifest_path.write_text(
            json.dumps(self.payload, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )

    def test_download_manifest_verifies_canonical_doi_terms_and_csv_hash(self):
        verified = verify_download_manifest(
            self.raw_path, self.manifest_path, self.root
        )
        self.assertTrue(verified["verified"])
        self.assertEqual(
            verified["persistent_id"], "doi:10.7910/DVN/N8XJME"
        )
        self.assertEqual(
            verified["raw_file"]["sha256"],
            hashlib.sha256(self.raw_bytes).hexdigest(),
        )
        self.assertEqual(
            verified["raw_file"]["size_bytes"], len(self.raw_bytes)
        )

    def test_wrong_doi_is_rejected(self):
        self.payload["source"]["persistent_id"] = "doi:10.0000/NOT-CANONICAL"
        self._write_manifest()
        with self.assertRaisesRegex(ValueError, "canonical Duolingo DOI"):
            verify_download_manifest(self.raw_path, self.manifest_path, self.root)

    def test_api_terms_confirmation_must_be_explicit(self):
        self.payload["terms_review"]["dataverse_api"][
            "user_confirmed_review_before_metadata_request"
        ] = False
        self._write_manifest()
        with self.assertRaisesRegex(ValueError, "API/General Terms review confirmation"):
            verify_download_manifest(self.raw_path, self.manifest_path, self.root)

    def test_dataset_terms_confirmation_must_be_explicit(self):
        self.payload["terms_review"]["dataset_specific"][
            "user_confirmed_review_before_download"
        ] = False
        self._write_manifest()
        with self.assertRaisesRegex(ValueError, "dataset-specific Terms review confirmation"):
            verify_download_manifest(self.raw_path, self.manifest_path, self.root)

    def test_legacy_single_confirmation_manifest_must_be_replaced(self):
        self.payload["schema_version"] = 1
        self._write_manifest()
        with self.assertRaisesRegex(ValueError, "re-download"):
            verify_download_manifest(self.raw_path, self.manifest_path, self.root)

    def test_download_checksum_must_match_dataverse_checksum(self):
        self.payload["download"]["source_checksum_actual"] = "0" * 32
        self._write_manifest()
        with self.assertRaisesRegex(ValueError, "checksum does not match"):
            verify_download_manifest(self.raw_path, self.manifest_path, self.root)

    def test_raw_csv_mutation_is_detected(self):
        self.raw_path.write_bytes(self.raw_bytes + b"tampered")
        with self.assertRaisesRegex(ValueError, "SHA-256 does not match"):
            verify_download_manifest(self.raw_path, self.manifest_path, self.root)

    def test_source_archive_mutation_is_detected(self):
        archive = self.root / "learning_traces.13m.csv.gz"
        archive.write_bytes(self.archive_bytes + b"tampered")
        with self.assertRaisesRegex(ValueError, "archive checksum"):
            verify_download_manifest(self.raw_path, self.manifest_path, self.root)

    def test_dataverse_archive_size_is_verified(self):
        self.payload["source"]["source_file_size_bytes"] = 999
        self._write_manifest()
        with self.assertRaisesRegex(ValueError, "Dataverse record"):
            verify_download_manifest(self.raw_path, self.manifest_path, self.root)

    def test_missing_source_archive_is_rejected(self):
        self.archive_path.unlink()
        with self.assertRaisesRegex(FileNotFoundError, "downloaded Dataverse archive is missing"):
            verify_download_manifest(self.raw_path, self.manifest_path, self.root)

    def test_archive_filename_cannot_escape_manifest_directory(self):
        self.payload["source"]["source_file_name"] = "../outside.gz"
        self._write_manifest()
        with self.assertRaisesRegex(ValueError, "missing or unsafe"):
            verify_download_manifest(self.raw_path, self.manifest_path, self.root)

    def test_preprocessed_summary_must_match_version_hashes_and_size(self):
        verified = verify_download_manifest(
            self.raw_path, self.manifest_path, self.root
        )
        summary_path = self.root / "summary_duolingo.json"
        source_provenance = {
            "verified": True,
            "persistent_id": verified["persistent_id"],
            "version_number": verified["version_number"],
            "raw_file_sha256": verified["raw_file"]["sha256"],
            "raw_file_size_bytes": verified["raw_file"]["size_bytes"],
            "download_manifest_sha256": verified["download_manifest"]["sha256"],
        }
        summary_path.write_text(
            json.dumps({"source_provenance": source_provenance}),
            encoding="utf-8",
        )
        result = verify_preprocessed_source(summary_path, verified)
        self.assertEqual(result, source_provenance)

        source_provenance["version_number"] = 2
        summary_path.write_text(
            json.dumps({"source_provenance": source_provenance}),
            encoding="utf-8",
        )
        with self.assertRaisesRegex(ValueError, "version_number"):
            verify_preprocessed_source(summary_path, verified)

    def test_unverified_or_malformed_summary_is_rejected(self):
        verified = verify_download_manifest(
            self.raw_path, self.manifest_path, self.root
        )
        summary_path = self.root / "summary_duolingo.json"
        summary_path.write_text(
            json.dumps({"source_provenance": {"verified": False}}),
            encoding="utf-8",
        )
        with self.assertRaisesRegex(ValueError, "no verified canonical source"):
            verify_preprocessed_source(summary_path, verified)

        summary_path.write_text("{", encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "unreadable"):
            verify_preprocessed_source(summary_path, verified)


if __name__ == "__main__":
    unittest.main()
