"""Strict validation for research result artifacts consumed by model comparisons."""

from __future__ import annotations

import math
from numbers import Integral, Real
from typing import Any


AKT_PROTOCOL = {
    "schema_version": 1,
    "split_unit": "user_id",
    "checkpoint_selection": "validation_global_auc",
    "test_evaluations": 1,
    "target_unit": "learner_lexeme_session",
    "target_definition": "outcome=1 iff p_recall >= 0.999",
    "sequence_target_policy": "each_interaction_once",
}


def validate_akt_artifact(payload: Any) -> tuple[bool, str]:
    """Accept only artifacts explicitly produced under the audited protocol."""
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
        if isinstance(value, bool) or not isinstance(value, Integral) or value < 0:
            return False, f"test.{key} must be a non-negative integer"
    if test["n_users_eval"] <= 0 or test["n_pairs"] <= 0 or test["n_predictions"] <= 0:
        return False, "test evaluation counts must all be positive"

    return True, "artifact matches the audited learner-disjoint evaluation protocol"


def _probability(value: Any) -> bool:
    return (
        isinstance(value, Real)
        and not isinstance(value, bool)
        and math.isfinite(float(value))
        and 0.0 <= float(value) <= 1.0
    )
