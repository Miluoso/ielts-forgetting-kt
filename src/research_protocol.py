"""Reproducible research artifacts and protocol validation.

Hashes are opaque fingerprints only; raw learner identifiers and source data
are never copied into result JSON files.
"""

from __future__ import annotations

import hashlib
import json
import math
import subprocess
from numbers import Integral, Real
from pathlib import Path
from typing import Any, Iterable


AKT_PROTOCOL = {
    "schema_version": 4,
    "split_unit": "user_id",
    "checkpoint_selection": "validation_global_auc",
    "test_evaluations": 1,
    "test_evaluation_policy": "all_sequences_or_seeded_sequence_cap",
    "target_unit": "learner_lexeme_session",
    "target_definition": "outcome=1 iff p_recall >= 0.999",
    "sequence_target_policy": "each_interaction_once",
    "uncertainty_method": "percentile_cluster_bootstrap",
    "uncertainty_unit": "user_id",
    "calibration_bins": 10,
    "confidence_level": 0.95,
}


def file_manifest(path: str | Path, root: str | Path) -> dict[str, Any]:
    """Return a streaming SHA-256 manifest for a file, without loading it all."""
    file_path = Path(path)
    if not file_path.is_file():
        raise FileNotFoundError(f"required research input is missing: {file_path}")
    root_path = Path(root).resolve()
    resolved = file_path.resolve()
    try:
        display_path = resolved.relative_to(root_path).as_posix()
    except ValueError:
        display_path = resolved.name

    digest = hashlib.sha256()
    size = 0
    with resolved.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            size += len(chunk)
            digest.update(chunk)
    return {
        "path": display_path,
        "size_bytes": size,
        "sha256": digest.hexdigest(),
    }


def verify_download_manifest(
    raw_csv_path: str | Path,
    manifest_path: str | Path,
    root: str | Path,
    *,
    expected_persistent_id: str = "doi:10.7910/DVN/N8XJME",
) -> dict[str, Any]:
    """Verify the downloaded raw CSV against its canonical Dataverse manifest."""
    raw_path = Path(raw_csv_path)
    provenance_path = Path(manifest_path)
    if not raw_path.is_file() or not provenance_path.is_file():
        raise FileNotFoundError(
            "canonical raw CSV or Dataverse provenance manifest is missing; "
            "run scripts/00_download.py and review the dataset Terms first"
        )
    try:
        payload = json.loads(provenance_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ValueError(f"download manifest is unreadable: {exc}") from exc
    if not isinstance(payload, dict) or payload.get("schema_version") != 2:
        raise ValueError(
            "unsupported Duolingo download manifest schema; re-download from "
            "Harvard Dataverse after confirming both API and dataset-specific terms"
        )
    source = payload.get("source")
    terms = payload.get("terms_review")
    download = payload.get("download")
    preprocessing_input = payload.get("preprocessing_input")
    if not isinstance(source, dict) or source.get("persistent_id") != expected_persistent_id:
        raise ValueError("raw data provenance does not point to the canonical Duolingo DOI")
    if not isinstance(terms, dict):
        raise ValueError("Dataverse Terms review provenance is missing")
    api_terms = terms.get("dataverse_api")
    dataset_terms = terms.get("dataset_specific")
    if (
        not isinstance(api_terms, dict)
        or api_terms.get("user_confirmed_review_before_metadata_request") is not True
    ):
        raise ValueError("Dataverse API/General Terms review confirmation is missing")
    if (
        not isinstance(dataset_terms, dict)
        or dataset_terms.get("user_confirmed_review_before_download") is not True
    ):
        raise ValueError("dataset-specific Terms review confirmation is missing")
    if not isinstance(download, dict) or not isinstance(preprocessing_input, dict):
        raise ValueError("download or preprocessing provenance details are missing")

    source_checksum = source.get("source_file_checksum")
    if not isinstance(source_checksum, dict):
        raise ValueError("source checksum metadata is missing")
    algorithm = str(source_checksum.get("algorithm", "")).replace("-", "").lower()
    expected_source_checksum = str(source_checksum.get("value", "")).lower()
    if algorithm not in {"md5", "sha256"} or not expected_source_checksum:
        raise ValueError("source checksum metadata is unsupported or empty")
    if (
        algorithm
        != str(download.get("source_checksum_algorithm", "")).replace("-", "").lower()
        or expected_source_checksum
        != str(download.get("source_checksum_expected", "")).lower()
    ):
        raise ValueError("download checksum expectation does not match the Dataverse record")

    archive_name = source.get("source_file_name")
    if (
        not isinstance(archive_name, str)
        or not archive_name
        or Path(archive_name).name != archive_name
    ):
        raise ValueError("Dataverse source archive filename is missing or unsafe")
    archive_path = provenance_path.parent / archive_name
    if not archive_path.is_file():
        raise FileNotFoundError(f"downloaded Dataverse archive is missing: {archive_path}")

    source_digest = hashlib.new(algorithm)
    archive_sha256 = hashlib.sha256()
    archive_size = 0
    with archive_path.open("rb") as archive:
        for chunk in iter(lambda: archive.read(1024 * 1024), b""):
            source_digest.update(chunk)
            archive_sha256.update(chunk)
            archive_size += len(chunk)
    actual_source_checksum = source_digest.hexdigest().lower()
    if actual_source_checksum != expected_source_checksum:
        raise ValueError("downloaded source archive checksum does not match Dataverse")
    if actual_source_checksum != str(download.get("source_checksum_actual", "")).lower():
        raise ValueError("manifest source checksum does not match the downloaded archive")
    if archive_sha256.hexdigest() != download.get("downloaded_sha256"):
        raise ValueError("downloaded archive SHA-256 does not match its manifest")

    downloaded_bytes = download.get("downloaded_bytes")
    if (
        isinstance(downloaded_bytes, bool)
        or not isinstance(downloaded_bytes, Integral)
        or downloaded_bytes != archive_size
    ):
        raise ValueError("downloaded archive byte count does not match its manifest")
    declared_source_size = source.get("source_file_size_bytes")
    if declared_source_size is not None and (
        isinstance(declared_source_size, bool)
        or not isinstance(declared_source_size, Integral)
        or declared_source_size != archive_size
    ):
        raise ValueError("downloaded archive size does not match the Dataverse record")

    raw_manifest = file_manifest(raw_path, root)
    if preprocessing_input.get("file_name") != raw_path.name:
        raise ValueError("manifest preprocessing filename does not match the raw CSV")
    if preprocessing_input.get("sha256") != raw_manifest["sha256"]:
        raise ValueError("raw CSV SHA-256 does not match the Dataverse download manifest")
    if preprocessing_input.get("size_bytes") != raw_manifest["size_bytes"]:
        raise ValueError("raw CSV byte size does not match the Dataverse download manifest")

    manifest_file = file_manifest(provenance_path, root)
    return {
        "verified": True,
        "persistent_id": expected_persistent_id,
        "version_number": source.get("version_number"),
        "raw_file": raw_manifest,
        "download_manifest": manifest_file,
    }


def verify_preprocessed_source(
    summary_path: str | Path,
    verified_source: dict[str, Any],
) -> dict[str, Any]:
    """Require the processed data summary to originate from the same raw file."""
    summary_file = Path(summary_path)
    if not summary_file.is_file():
        raise FileNotFoundError(f"preprocessing summary is missing: {summary_file}")
    try:
        summary = json.loads(summary_file.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ValueError(f"preprocessing summary is unreadable: {exc}") from exc
    recorded = summary.get("source_provenance") if isinstance(summary, dict) else None
    if not isinstance(recorded, dict) or recorded.get("verified") is not True:
        raise ValueError("processed data has no verified canonical source provenance")
    comparisons = (
        ("persistent_id", verified_source.get("persistent_id")),
        ("version_number", verified_source.get("version_number")),
        ("raw_file_sha256", (verified_source.get("raw_file") or {}).get("sha256")),
        ("raw_file_size_bytes", (verified_source.get("raw_file") or {}).get("size_bytes")),
        ("download_manifest_sha256", (verified_source.get("download_manifest") or {}).get("sha256")),
    )
    for key, expected in comparisons:
        if recorded.get(key) != expected:
            raise ValueError(f"processed data source provenance mismatch: {key}")
    return recorded


def stable_id_manifest(values: Iterable[Any]) -> dict[str, Any]:
    """Hash unique typed IDs in a stable order; never return the IDs themselves."""
    canonical = sorted({_canonical_identifier(value) for value in values})
    digest = hashlib.sha256()
    for item in canonical:
        encoded = item.encode("utf-8")
        digest.update(len(encoded).to_bytes(8, "big"))
        digest.update(encoded)
    return {"count": len(canonical), "sha256": digest.hexdigest()}


def git_revision(root: str | Path) -> str | None:
    """Read the checked-out Git revision when the run occurs in a clone."""
    try:
        completed = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=Path(root),
            check=True,
            capture_output=True,
            text=True,
            timeout=3,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    revision = completed.stdout.strip()
    return revision if len(revision) == 40 else None


def _canonical_identifier(value: Any) -> str:
    if hasattr(value, "item") and callable(value.item):
        value = value.item()
    if value is None:
        raise ValueError("split IDs must not contain null values")
    if isinstance(value, float) and not math.isfinite(value):
        raise ValueError("split IDs must not contain non-finite values")
    if isinstance(value, (str, int, float, bool)):
        kind = type(value).__name__
        if isinstance(value, float):
            normalized: Any = value.hex()
        else:
            normalized = value
        return json.dumps([kind, normalized], ensure_ascii=False, separators=(",", ":"))
    raise TypeError(f"unsupported split ID type: {type(value).__name__}")


def validate_akt_artifact(payload: Any) -> tuple[bool, str]:
    """Accept only artifacts with audited evaluation and reproduction metadata."""
    if not isinstance(payload, dict):
        return False, "artifact root must be a JSON object"
    if payload.get("protocol") != AKT_PROTOCOL:
        return False, "missing or incompatible audited protocol metadata"

    setup = payload.get("setup")
    if not isinstance(setup, str) or "user-disjoint train/validation/test" not in setup:
        return False, "artifact does not declare learner-disjoint train/validation/test"

    for key in ("train_users", "validation_users", "test_users"):
        value = payload.get(key)
        if isinstance(value, bool) or not isinstance(value, Integral) or value <= 0:
            return False, f"{key} must be a positive integer"

    best = payload.get("best_validation")
    if not isinstance(best, dict) or not _probability(best.get("auc")):
        return False, "best_validation.auc is missing or invalid"
    if (
        isinstance(best.get("n_users_eval"), bool)
        or not isinstance(best.get("n_users_eval"), Integral)
        or best["n_users_eval"] <= 0
        or not _valid_id_manifest(best.get("eligible_users_manifest"))
        or best["eligible_users_manifest"]["count"] != best["n_users_eval"]
    ):
        return False, "best_validation eligible-learner manifest is missing or inconsistent"

    test = payload.get("test")
    if not isinstance(test, dict):
        return False, "held-out test metrics are missing"
    for key in (
        "auc",
        "within_user_auc_pair_weighted",
        "within_user_auc_macro",
    ):
        if not _probability(test.get(key)):
            return False, f"test.{key} is missing or invalid"

    for key in ("n_users_eval", "n_pairs", "n_predictions"):
        value = test.get(key)
        if isinstance(value, bool) or not isinstance(value, Integral) or value <= 0:
            return False, f"test.{key} must be a positive integer"
    if test["n_users_eval"] > payload["test_users"]:
        return False, "evaluated test users exceed the held-out test split"
    if (
        not _valid_id_manifest(test.get("eligible_users_manifest"))
        or test["eligible_users_manifest"]["count"] != test["n_users_eval"]
    ):
        return False, "test eligible-learner manifest is missing or inconsistent"

    inference = test.get("inference")
    if not isinstance(inference, dict):
        return False, "test learner-cluster inference diagnostics are missing"
    bootstrap = inference.get("bootstrap")
    if not isinstance(bootstrap, dict):
        return False, "test bootstrap configuration is missing"
    if (
        bootstrap.get("unit") != "user_id"
        or bootstrap.get("method") != "percentile_cluster_bootstrap"
        or bootstrap.get("global_auc_ci")
        != "exact_tie_aware_weighted_auc_percentile_cluster_bootstrap"
    ):
        return False, "test bootstrap method or unit is incompatible"
    resamples = bootstrap.get("resamples")
    if isinstance(resamples, bool) or not isinstance(resamples, Integral) or resamples < 100:
        return False, "test bootstrap resamples must be at least 100"
    bootstrap_seed = bootstrap.get("seed")
    if isinstance(bootstrap_seed, bool) or not isinstance(bootstrap_seed, Integral):
        return False, "test bootstrap seed is invalid"
    confidence_level = bootstrap.get("confidence_level")
    if (
        not _probability(confidence_level)
        or not 0.5 < confidence_level < 1.0
        or not math.isclose(
            float(confidence_level), AKT_PROTOCOL["confidence_level"], abs_tol=1e-12
        )
    ):
        return False, "test bootstrap confidence level is invalid"
    if bootstrap.get("ece_bins") != AKT_PROTOCOL["calibration_bins"]:
        return False, "test calibration bin count is incompatible"
    if bootstrap.get("ece_bin_strategy") != "equal_width":
        return False, "test calibration bin strategy is incompatible"

    for key in ("n_users", "n_users_with_both_classes", "n_pairs"):
        value = inference.get(key)
        if isinstance(value, bool) or not isinstance(value, Integral) or value < 0:
            return False, f"test inference {key} is invalid"
    if (
        inference["n_users"] <= 0
        or inference["n_users"] > payload["test_users"]
        or inference["n_users_with_both_classes"] != test["n_users_eval"]
        or inference["n_pairs"] != test["n_pairs"]
    ):
        return False, "test inference learner counts do not match test metrics"

    point = inference.get("point_estimate")
    if not isinstance(point, dict):
        return False, "test inference point estimates are missing"
    point_keys = (
        "global_auc",
        "within_user_auc_pair_weighted",
        "within_user_auc_learner_macro",
        "brier",
        "log_loss",
        "ece_equal_width",
    )
    for key in point_keys:
        value = point.get(key)
        if not isinstance(value, Real) or isinstance(value, bool) or not math.isfinite(float(value)):
            return False, f"test inference point estimate {key} is invalid"
        if key != "log_loss" and not 0.0 <= float(value) <= 1.0:
            return False, f"test inference point estimate {key} is outside [0, 1]"
        if key == "log_loss" and float(value) < 0.0:
            return False, "test inference point estimate log_loss is negative"
    for inference_key, test_key in (
        ("global_auc", "auc"),
        ("within_user_auc_pair_weighted", "within_user_auc_pair_weighted"),
        ("within_user_auc_learner_macro", "within_user_auc_macro"),
        ("brier", "brier"),
        ("log_loss", "log_loss"),
    ):
        if not math.isclose(
            float(point[inference_key]), float(test[test_key]), rel_tol=0.0, abs_tol=1e-5
        ):
            return False, f"test inference {inference_key} disagrees with test metric"

    intervals = inference.get("confidence_intervals")
    required_intervals = (
        "global_auc",
        "within_user_auc_pair_weighted",
        "within_user_auc_learner_macro",
        "brier",
        "log_loss",
        "ece_equal_width",
    )
    if not isinstance(intervals, dict):
        return False, "test confidence intervals are missing"
    for key in required_intervals:
        interval = intervals.get(key)
        if not isinstance(interval, dict):
            return False, f"test confidence interval {key} is missing"
        lower, upper = interval.get("lower"), interval.get("upper")
        valid_count = interval.get("valid_resamples")
        if (
            not isinstance(lower, Real) or isinstance(lower, bool)
            or not isinstance(upper, Real) or isinstance(upper, bool)
            or not math.isfinite(float(lower)) or not math.isfinite(float(upper))
            or float(lower) > float(upper)
        ):
            return False, f"test confidence interval {key} bounds are invalid"
        if (
            isinstance(valid_count, bool)
            or not isinstance(valid_count, Integral)
            or valid_count < math.ceil(0.8 * resamples)
            or valid_count > resamples
        ):
            return False, f"test confidence interval {key} has too few valid resamples"
        if float(lower) < 0.0 or (
            key != "log_loss" and float(upper) > 1.0
        ):
            return False, f"test confidence interval {key} is outside its valid range"

    calibration_bins = inference.get("calibration_bins")
    if not isinstance(calibration_bins, list) or len(calibration_bins) != AKT_PROTOCOL["calibration_bins"]:
        return False, "test calibration bin diagnostics are missing"
    calibration_count = 0
    for expected_bin, calibration_bin in enumerate(calibration_bins):
        if not isinstance(calibration_bin, dict) or calibration_bin.get("bin") != expected_bin:
            return False, "test calibration bins are not ordered or identified"
        count = calibration_bin.get("n")
        if isinstance(count, bool) or not isinstance(count, Integral) or count < 0:
            return False, "test calibration bin count is invalid"
        calibration_count += count
        for key in ("mean_probability", "observed_rate"):
            value = calibration_bin.get(key)
            if count == 0:
                if value is not None:
                    return False, "empty calibration bins must have null rates"
            elif not _probability(value):
                return False, f"test calibration bin {key} is invalid"
    if calibration_count != test["n_predictions"]:
        return False, "test calibration bin counts do not match evaluated predictions"

    reproducibility = payload.get("reproducibility")
    if not isinstance(reproducibility, dict) or reproducibility.get("schema_version") != 1:
        return False, "reproducibility metadata is missing or unsupported"
    if not isinstance(reproducibility.get("run_command"), list) or not reproducibility["run_command"]:
        return False, "reproducibility.run_command is missing"
    if not isinstance(reproducibility.get("experiment_config"), dict):
        return False, "reproducibility.experiment_config is missing"
    if reproducibility["experiment_config"].get("seed") != payload.get("seed"):
        return False, "experiment seed does not match result seed"
    if reproducibility["experiment_config"].get("bootstrap_resamples") != resamples:
        return False, "bootstrap resamples do not match experiment configuration"

    randomness = reproducibility.get("randomness")
    if not isinstance(randomness, dict):
        return False, "reproducibility.randomness is missing"
    if randomness.get("bootstrap_seed") != bootstrap_seed:
        return False, "bootstrap seed does not match reproducibility metadata"
    if bootstrap_seed != payload["seed"] + 4:
        return False, "bootstrap seed does not follow the declared experiment seed policy"

    for manifest_name, required in (
        ("data_manifest", (
            "raw", "download_manifest", "processed_summary",
            "train", "test", "typology",
        )),
        ("code_manifest", (
            "training_script", "download_script", "preprocess_script",
            "model_module", "features_module", "metrics_module",
            "protocol_module", "requirements",
        )),
    ):
        manifest = reproducibility.get(manifest_name)
        if not isinstance(manifest, dict):
            return False, f"reproducibility.{manifest_name} is missing"
        for key in required:
            if not _valid_file_manifest(manifest.get(key)):
                return False, f"reproducibility.{manifest_name}.{key} is invalid"

    source_provenance = reproducibility.get("source_provenance")
    data_manifest = reproducibility.get("data_manifest")
    if not isinstance(source_provenance, dict) or source_provenance.get("verified") is not True:
        return False, "canonical raw-data provenance is missing or unverified"
    if source_provenance.get("persistent_id") != "doi:10.7910/DVN/N8XJME":
        return False, "raw-data provenance does not match the canonical Duolingo DOI"
    raw_manifest = data_manifest.get("raw") if isinstance(data_manifest, dict) else None
    download_manifest = data_manifest.get("download_manifest") if isinstance(data_manifest, dict) else None
    if not isinstance(raw_manifest, dict) or not isinstance(download_manifest, dict):
        return False, "raw data or download provenance manifest is missing"
    if source_provenance.get("raw_file_sha256") != raw_manifest.get("sha256"):
        return False, "verified raw-data SHA-256 does not match the result data manifest"
    if source_provenance.get("download_manifest_sha256") != download_manifest.get("sha256"):
        return False, "download manifest SHA-256 does not match the verified preprocessing source"

    split_manifest = reproducibility.get("split_manifest")
    if not isinstance(split_manifest, dict):
        return False, "reproducibility.split_manifest is missing"
    for split in ("train", "validation", "test"):
        item = split_manifest.get(split)
        if not _valid_id_manifest(item):
            return False, f"reproducibility.split_manifest.{split} is invalid"
        expected_count = payload[f"{split}_users"]
        if item["count"] != expected_count:
            return False, f"{split} split hash count does not match user count"

    environment = reproducibility.get("environment")
    if not isinstance(environment, dict):
        return False, "reproducibility.environment is missing"
    for key in ("python", "platform", "numpy", "pandas", "scikit_learn", "pytorch", "device"):
        if not isinstance(environment.get(key), str) or not environment[key]:
            return False, f"reproducibility.environment.{key} is missing"

    for key in (
        "numpy_seed", "torch_seed", "validation_split_seed",
        "train_sequence_cap_seed", "validation_sequence_cap_seed",
        "test_sequence_cap_seed", "bootstrap_seed",
    ):
        value = randomness.get(key)
        if isinstance(value, bool) or not isinstance(value, Integral):
            return False, f"reproducibility.randomness.{key} is invalid"

    sampling = reproducibility.get("evaluation_sampling")
    if not isinstance(sampling, dict):
        return False, "reproducibility.evaluation_sampling is missing"
    for split in ("train", "validation", "test"):
        if not _valid_sampling_manifest(sampling.get(split)):
            return False, f"reproducibility.evaluation_sampling.{split} is invalid"
    if sampling["test"]["evaluated_sequences"] != payload.get("test_sequences"):
        return False, "test sequence sampling does not match evaluated sequence count"

    return True, "artifact matches audited evaluation and reproducibility protocol"


def _valid_sha256(value: Any) -> bool:
    if not isinstance(value, str) or len(value) != 64:
        return False
    try:
        int(value, 16)
    except ValueError:
        return False
    return True


def _valid_file_manifest(value: Any) -> bool:
    return (
        isinstance(value, dict)
        and isinstance(value.get("path"), str)
        and bool(value["path"])
        and isinstance(value.get("size_bytes"), Integral)
        and not isinstance(value.get("size_bytes"), bool)
        and value["size_bytes"] > 0
        and _valid_sha256(value.get("sha256"))
    )


def _valid_id_manifest(value: Any) -> bool:
    return (
        isinstance(value, dict)
        and isinstance(value.get("count"), Integral)
        and not isinstance(value.get("count"), bool)
        and value["count"] > 0
        and _valid_sha256(value.get("sha256"))
    )


def _valid_sampling_manifest(value: Any) -> bool:
    if not isinstance(value, dict):
        return False
    for key in ("available_sequences", "evaluated_sequences", "cap", "seed"):
        item = value.get(key)
        if isinstance(item, bool) or not isinstance(item, Integral) or item < 0:
            return False
    if value["available_sequences"] <= 0 or value["evaluated_sequences"] <= 0 or value["cap"] <= 0:
        return False
    if value["evaluated_sequences"] > value["available_sequences"]:
        return False
    strategy = value.get("strategy")
    if strategy not in ("all_sequences", "seeded_random_without_replacement_sorted_indices"):
        return False
    if strategy == "all_sequences" and value["evaluated_sequences"] != value["available_sequences"]:
        return False
    if strategy == "seeded_random_without_replacement_sorted_indices" and (
        value["evaluated_sequences"] >= value["available_sequences"]
    ):
        return False
    return True


def _probability(value: Any) -> bool:
    return (
        isinstance(value, Real)
        and not isinstance(value, bool)
        and math.isfinite(float(value))
        and 0.0 <= float(value) <= 1.0
    )
