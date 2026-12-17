"""Pure data preparation helpers for the learner-sequence research pipeline.

These helpers deliberately do not import torch so data-contract tests can run in
lightweight CI without downloading the model-training stack.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
TRAIN = ROOT / "data" / "processed" / "train_duolingo.parquet"
TEST = ROOT / "data" / "processed" / "test_duolingo.parquet"
TYPOLOGY = ROOT / "results" / "error_typology.csv"

GAP_EDGES = np.array([0, 1, 3, 7, 14, 30, 90, 365, 10**9])
FREQ_BINS = [0, 10, 100, 1000, 10000, 10**9]
FREQ_LABELS = ["<10", "10-1e2", "1e2-1e3", "1e3-1e4", ">1e4"]


def gap_bucket(gap_days: np.ndarray) -> np.ndarray:
    values = np.asarray(gap_days, dtype=np.float64)
    idx = np.digitize(values, GAP_EDGES)
    out = np.clip(idx, 0, len(GAP_EDGES) - 1).astype(np.int64)
    out[values <= 0] = 0
    return out


def load_split(path: Path) -> pd.DataFrame:
    df = pd.read_parquet(
        path, columns=["user_id", "item_id", "t_days", "outcome", "gap_days", "history_seen"]
    )
    typ = pd.read_csv(TYPOLOGY, usecols=["lexeme_id", "category"], dtype={"lexeme_id": str})
    df = df.merge(typ, left_on="item_id", right_on="lexeme_id", how="left")
    df["category"] = df["category"].fillna("other")
    return df


def split_users_for_validation(
    df: pd.DataFrame,
    validation_fraction: float = 0.15,
    seed: int = 42,
    user_col: str = "user_id",
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Split existing training users into disjoint fit/validation cohorts."""
    if user_col not in df.columns:
        raise KeyError(f"missing user column: {user_col}")
    if not 0.0 < validation_fraction < 1.0:
        raise ValueError("validation_fraction must be strictly between 0 and 1")

    users = pd.unique(df[user_col].dropna())
    if len(users) < 2:
        raise ValueError("at least two distinct users are required for a group split")
    n_validation = min(
        len(users) - 1, max(1, int(round(len(users) * validation_fraction)))
    )
    shuffled = np.random.default_rng(seed).permutation(users)
    validation_users = set(shuffled[:n_validation].tolist())
    is_validation = df[user_col].isin(validation_users)
    fit = df.loc[~is_validation].copy()
    validation = df.loc[is_validation].copy()
    if fit.empty or validation.empty:
        raise ValueError("group split produced an empty partition")
    return fit, validation


def build_skill_map(tr: pd.DataFrame, mode: str = "item") -> tuple[dict, int]:
    """Build the skill vocabulary from the fit partition only."""
    if mode == "item":
        skills = sorted(tr["item_id"].dropna().unique())
        return {s: i for i, s in enumerate(skills)}, len(skills)
    if mode != "category":
        raise ValueError("mode must be 'item' or 'category'")
    freq = tr["item_id"].value_counts()
    bucket = pd.cut(tr["item_id"].map(freq), bins=FREQ_BINS, labels=FREQ_LABELS).astype(str)
    skills = sorted((tr.assign(fb=bucket)["category"].astype(str) + "|" + bucket).unique())
    return {s: i for i, s in enumerate(skills)}, len(skills)


def attach_skill(
    df: pd.DataFrame, freq: pd.Series, smap: dict, mode: str = "item"
) -> pd.DataFrame:
    """Map known skills to 0..n-1 and unseen skills to the dedicated n (UNK) ID."""
    out = df.copy()
    unknown_id = len(smap)
    if mode == "item":
        out["skill_id"] = out["item_id"].map(smap).fillna(unknown_id).astype(np.int64)
        out["_history_key"] = out["item_id"].map(lambda value: f"item:{value}")
        return out
    if mode != "category":
        raise ValueError("mode must be 'item' or 'category'")
    bucket = pd.cut(out["item_id"].map(freq), bins=FREQ_BINS, labels=FREQ_LABELS).astype(str)
    key = out["category"].astype(str) + "|" + bucket
    out["skill_id"] = key.map(smap).fillna(unknown_id).astype(np.int64)
    out["_history_key"] = key.astype(str)
    return out


def attach_hist_rate(df: pd.DataFrame) -> pd.DataFrame:
    """Attach the user's history strictly before the current timestamp.

    Events sharing the same user, skill/history key, and timestamp are
    simultaneous; their outcomes do not leak into one another.
    """
    out = df.copy()
    if "_history_key" not in out.columns:
        if "skill_id" not in out.columns:
            raise KeyError("attach_skill must run before attach_hist_rate")
        out["_history_key"] = out["skill_id"].astype(str)

    out["__akt_order"] = np.arange(len(out), dtype=np.int64)
    out = out.sort_values(["user_id", "_history_key", "t_days"], kind="mergesort").copy()
    group_keys = ["user_id", "_history_key"]
    time_keys = group_keys + ["t_days"]
    blocks = (
        out.groupby(time_keys, sort=False, dropna=False)["outcome"]
        .agg(block_correct="sum", block_seen="size")
        .reset_index()
    )
    grouped = blocks.groupby(group_keys, sort=False, dropna=False)
    blocks["prior_correct"] = grouped["block_correct"].cumsum() - blocks["block_correct"]
    blocks["prior_seen"] = grouped["block_seen"].cumsum() - blocks["block_seen"]
    blocks["prior_rate"] = np.where(
        blocks["prior_seen"] > 0,
        blocks["prior_correct"] / blocks["prior_seen"].clip(lower=1),
        np.nan,
    )
    out = out.merge(
        blocks[time_keys + ["prior_rate"]],
        on=time_keys,
        how="left",
        sort=False,
        validate="many_to_one",
    )
    rate = out["prior_rate"].to_numpy(dtype=np.float64)
    bucket = np.zeros(len(out), dtype=np.int64)
    valid = np.isfinite(rate)
    bucket[valid] = np.clip(np.floor(rate[valid] * 5).astype(np.int64), 0, 4) + 1
    out["hist_bucket"] = bucket
    out = out.sort_values("__akt_order", kind="mergesort")
    return out.drop(columns=["__akt_order", "prior_rate"]).reset_index(drop=True)


def to_sequences(
    df: pd.DataFrame, max_len: int, stride: int, min_len: int
) -> list[dict]:
    """Create learner windows with an explicit, non-overlapping target mask.

    For overlapping windows, the first stride events in later windows provide
    context only. Each retained target is therefore evaluated exactly once.
    For non-overlapping windows, the first event remains context-only.
    """
    if max_len < 2:
        raise ValueError("max_len must be at least 2")
    if stride < 1 or stride > max_len:
        raise ValueError("stride must be between 1 and max_len")
    if min_len < 2 or min_len > max_len:
        raise ValueError("min_len must be between 2 and max_len")

    ordered = df.sort_values(["user_id", "t_days"], kind="mergesort")
    has_hist = "hist_bucket" in ordered.columns
    has_cat = "cat_id" in ordered.columns
    seqs: list[dict] = []

    for uid, group in ordered.groupby("user_id", sort=False):
        if len(group) < min_len:
            continue
        skill = group["skill_id"].to_numpy(np.int64)
        correct = group["outcome"].to_numpy(np.int64)
        gapb = gap_bucket(group["gap_days"].to_numpy(np.float64))
        histb = (
            group["hist_bucket"].to_numpy(np.int64)
            if has_hist else np.zeros(len(group), np.int64)
        )
        catb = (
            group["cat_id"].to_numpy(np.int64)
            if has_cat else np.zeros(len(group), np.int64)
        )
        event_ids = (
            group["event_id"].to_numpy()
            if "event_id" in group.columns else np.arange(len(group), dtype=np.int64)
        )

        n = len(group)
        starts = range(0, max(1, n - 1), stride) if n > max_len else [0]
        for start in starts:
            end = min(start + max_len, n)
            window_len = end - start
            if window_len < min_len:
                break
            target_start = 1 if start == 0 or stride == max_len else min(stride, window_len)
            score_mask = np.arange(window_len) >= target_start
            seqs.append({
                "skill": skill[start:end],
                "correct": correct[start:end],
                "gap": gapb[start:end],
                "hist": histb[start:end],
                "cat": catb[start:end],
                "event_id": event_ids[start:end],
                "score_mask": score_mask,
                "user": uid,
            })
            if end >= n:
                break
    return seqs
