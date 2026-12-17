"""特征工程：把标准事件表扩展成建模特征（纯 numpy 实现，13M 行可跑）。

标准事件表 schema（由 loaders 产出）：
    user_id   : 学习者编号（切分单位）
    item_id   : 知识点编号（卡片 / 词汇项 / 错误类型）
    event_ts  : 归一化的绝对 Unix 时间戳（秒，UTC）
    t_days    : 距该学习者首个事件的天数（学习者内相对时间轴，单调不减；不能用于全局日历时间切分）
    rating    : 1..4（越大越轻松）
    outcome   : 0=遗忘/答错，1=记住/答对
    state     : 学习阶段（无则 -1）
    duration  : 单次耗时 ms（无则 NaN）
    elapsed_days : 距上次复习天数，首次为 -1

设计原则：
1. 任何特征只能使用"当前事件之前"的信息，避免未来信息泄漏。
2. 时间窗统计排除当前行本身。
3. 缺失值不用 0 填充，用显式 -1 标记"无历史"，让模型学到"新卡"语义。
4. 性能：按 user_id 分段 + searchsorted，避免 per-row 的 pandas 赋值。
"""

from __future__ import annotations

import numpy as np
import pandas as pd

WINDOWS = (1, 7, 30)


def _segment_bounds(uid: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """返回每个学习者段的 [start, end) 边界（要求 uid 已排序）。"""
    if len(uid) == 0:
        return np.array([0]), np.array([0])
    starts = np.flatnonzero(np.r_[True, uid[1:] != uid[:-1]])
    ends = np.r_[starts[1:], len(uid)]
    return starts, ends


def add_sequence_features(df: pd.DataFrame, windows=WINDOWS) -> pd.DataFrame:
    """为每个事件追加：历史复习次数、间隔、时间窗成功率、可提取性代理。"""
    df = df.sort_values(["user_id", "t_days"], kind="mergesort").reset_index(drop=True)
    n = len(df)

    uid = df["user_id"].to_numpy()
    t = df["t_days"].to_numpy(np.float64)
    y = df["outcome"].to_numpy(np.float64)
    gap = df["elapsed_days"].to_numpy(np.float64)

    is_new = (gap < 0).astype(np.int8)
    gap_clipped = np.where(gap < 0, 0.0, gap)
    df["is_new"] = is_new
    df["gap_days"] = gap_clipped.astype(np.float32)
    # log 变换：间隔分布长尾极重，线性刻度会让模型只学到"很久没复习"这一条规则
    df["log_gap"] = np.log1p(gap_clipped).astype(np.float32)

    # ---- 时间窗特征（严格排除当前行）
    out = {}
    for w in windows:
        out[f"cnt_{w}d"] = np.zeros(n, np.float32)
        out[f"succ_rate_{w}d"] = np.full(n, -1.0, np.float32)
    out["n_reviews_before"] = np.zeros(n, np.int32)
    out["avg_gap_before"] = np.full(n, -1.0, np.float32)
    out["retrievability_proxy"] = np.full(n, -1.0, np.float32)

    starts, ends = _segment_bounds(uid)
    for s, e in zip(starts, ends):
        m = e - s
        tt = t[s:e]
        yy = y[s:e]
        pref = np.concatenate(([0.0], np.cumsum(yy)))  # 长度 m+1
        pos = np.arange(m)  # 当前行之前的事件数（段内）

        for w in windows:
            left = np.searchsorted(tt, tt - w, side="left")
            cnt = pos - left
            succ = pref[pos] - pref[left]
            out[f"cnt_{w}d"][s:e] = cnt
            rate = np.where(cnt > 0, succ / np.maximum(cnt, 1), -1.0)
            out[f"succ_rate_{w}d"][s:e] = rate

        out["n_reviews_before"][s:e] = pos

        if m > 1:
            dt = np.diff(tt)
            cum = np.concatenate(([0.0], np.cumsum(dt)))
            avg = np.where(pos > 0, cum / np.maximum(pos, 1), -1.0)
        else:
            avg = np.full(m, -1.0)
        out["avg_gap_before"][s:e] = avg

        # FSRS 可提取性代理：R = exp(-gap / S)，S 用历史平均间隔近似（下限 1 天防爆炸）
        S = np.maximum(avg, 1.0)
        r = np.exp(-gap[s:e] / S)
        out["retrievability_proxy"][s:e] = np.where(pos > 0, r, -1.0)

    for k, v in out.items():
        df[k] = v

    # ---- 知识点级历史（KT 的核心信号），pandas 向量化实现，严格排除当前行
    g_item = df.groupby(["user_id", "item_id"], sort=False)
    df["item_seen_before"] = g_item.cumcount().astype(np.int32)
    item_cum = g_item["outcome"].cumsum() - df["outcome"]
    df["item_correct_before"] = item_cum.astype(np.int32)
    df["item_succ_rate_before"] = np.where(
        df["item_seen_before"] > 0,
        df["item_correct_before"] / np.maximum(df["item_seen_before"], 1),
        -1.0,
    ).astype(np.float32)

    # ---- 学习者上一条记录的表现（"最近一次状态"）
    g_user = df.groupby("user_id", sort=False)
    df["prev_outcome"] = g_user["outcome"].shift(1).fillna(-1).astype(np.int8)
    df["prev_gap"] = g_user["gap_days"].shift(1).fillna(-1).astype(np.float32)

    # ---- 学习者整体水平（该学习者此前的总成功率），反映"这个学习者本身有多稳"
    user_seen = g_user.cumcount().astype(np.int32)
    user_correct = g_user["outcome"].cumsum() - df["outcome"]
    df["user_seen_before"] = user_seen
    df["user_succ_rate_before"] = np.where(
        user_seen > 0, user_correct / np.maximum(user_seen, 1), -1.0
    ).astype(np.float32)

    # ---- 交互项：间隔效应随熟练度变化（这正是 Simpson 悖论的建模出口）
    df["gap_x_experience"] = (
        np.log1p(df["gap_days"].to_numpy(np.float64))
        * np.log1p(np.maximum(df["item_seen_before"].to_numpy(), 0))
    ).astype(np.float32)

    return df



def add_item_target_encoding(
    train: pd.DataFrame,
    test: pd.DataFrame,
    prior_strength: float = 20.0,
    *,
    n_splits: int = 5,
    seed: int = 42,
    group_col: str = "user_id",
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Add smoothed item priors with learner-group cross-fitting on train.

    Each training learner is encoded using item outcomes from other training
    learners only. This prevents a row's own target (or its learner's other
    targets) from entering its training feature. The held-out test mapping is
    fit once on the complete training partition; test labels are never used.
    """
    required = {"item_id", "outcome", group_col}
    if not required.issubset(train.columns) or not required.issubset(test.columns):
        raise ValueError(
            f"train and test must contain item_id, outcome, and {group_col}"
        )
    if train.empty:
        raise ValueError("training partition must not be empty")
    if isinstance(n_splits, bool) or not isinstance(n_splits, int) or n_splits < 2:
        raise ValueError("n_splits must be an integer of at least 2")
    if not np.isfinite(prior_strength) or prior_strength < 0:
        raise ValueError("prior_strength must be finite and non-negative")

    for name, frame in (("train", train), ("test", test)):
        if frame["item_id"].isna().any() or frame[group_col].isna().any():
            raise ValueError(f"{name} item_id and {group_col} must not be missing")
        labels = pd.to_numeric(frame["outcome"], errors="coerce").to_numpy(
            dtype=np.float64
        )
        if not np.isfinite(labels).all() or not np.isin(labels, [0.0, 1.0]).all():
            raise ValueError(f"{name} outcome must contain only finite binary labels")
        frame["outcome"] = labels.astype(np.int8)

    test_groups = pd.Index(pd.unique(test[group_col]))
    if train[group_col].isin(test_groups).any():
        raise ValueError("train/test learner groups overlap; split must be learner-disjoint")

    groups = np.asarray(pd.unique(train[group_col]), dtype=object)
    if len(groups) < 2:
        raise ValueError("at least two training learner groups are required")
    n_folds = min(n_splits, len(groups))
    rng = np.random.default_rng(seed)
    rng.shuffle(groups)
    fold_groups = np.array_split(groups, n_folds)

    def fit_mapping(frame: pd.DataFrame):
        global_rate = float(frame["outcome"].mean())
        stats = frame.groupby("item_id", sort=False)["outcome"].agg(["mean", "size"])
        smoothed = (
            stats["mean"] * stats["size"] + global_rate * prior_strength
        ) / (stats["size"] + prior_strength)
        return global_rate, smoothed

    train_groups = train[group_col]
    encoded_train = np.empty(len(train), dtype=np.float64)
    for held_out_groups in fold_groups:
        held_out = train_groups.isin(held_out_groups).to_numpy()
        fit_rows = train.loc[~held_out]
        if fit_rows.empty:
            raise ValueError("cross-fit fold leaves no training learners for encoding")
        global_rate, smoothed = fit_mapping(fit_rows)
        encoded_train[held_out] = (
            train.loc[held_out, "item_id"].map(smoothed).fillna(global_rate).to_numpy()
        )

    global_rate, smoothed = fit_mapping(train)
    train["item_rate"] = encoded_train.astype(np.float32)
    test["item_rate"] = (
        test["item_id"].map(smoothed).fillna(global_rate).to_numpy(dtype=np.float32)
    )
    return train, test

def encode_with_unknown(values: pd.Series, mapping: dict) -> np.ndarray:
    """Map known values to learned IDs and reserve len(mapping) as UNK."""
    return values.map(mapping).fillna(len(mapping)).astype(np.int64).to_numpy()


def sequence_window_slices(
    length: int,
    max_len: int,
    stride: int,
    min_len: int,
) -> list[tuple[int, int, int]]:
    """Return (start, end, target_start) windows with each target counted once.

    Overlap remains available as left-context, but repeated targets from
    overlapping windows are masked out. The first element of every window is
    context-only because the model predicts the next interaction. The last
    window is shifted left when necessary so a short tail is not silently lost.
    """
    if length < 0:
        raise ValueError("length must be non-negative")
    if max_len < 2:
        raise ValueError("max_len must be at least 2")
    if not 1 <= stride <= max_len:
        raise ValueError("stride must be between 1 and max_len")
    if not 2 <= min_len <= max_len:
        raise ValueError("min_len must be between 2 and max_len")
    if length < min_len:
        return []

    # A caller requesting non-overlapping chunks still needs one previous item
    # as context to predict the first item of the next chunk.
    effective_stride = min(stride, max_len - 1)
    windows: list[tuple[int, int, int]] = []
    start = 0
    while start < length - 1:
        end = min(start + max_len, length)
        if end - start < min_len:
            break

        target_start = 1 if not windows else max(1, windows[-1][1] - start)
        if target_start < end - start:
            windows.append((start, end, target_start))
        if end >= length:
            break

        next_start = start + effective_stride
        if length - next_start < min_len:
            next_start = length - max_len
        if next_start <= start:
            break
        start = next_start
    return windows

def group_split_by_user(df: pd.DataFrame, test_size: float = 0.2, seed: int = 42) -> tuple:
    """按 user_id 切分训练/测试集。

    绝不能随机切行：同一学习者的相邻事件高度相关，随机切会让测试集"见过"该学习者的
    学习习惯，AUC 虚高（泄漏）。这里以学习者为单位切分，模拟"对新学习者是否有效"。
    """
    users = np.array(sorted(df["user_id"].unique()))
    rng = np.random.default_rng(seed)
    rng.shuffle(users)
    n_test = max(1, int(len(users) * test_size))
    test_users = set(users[:n_test].tolist())
    mask = df["user_id"].isin(test_users).to_numpy()
    return df.loc[~mask].reset_index(drop=True), df.loc[mask].reset_index(drop=True)

def split_by_calendar_time(
    df: pd.DataFrame,
    cutoff_unix_seconds: float,
    *,
    timestamp_col: str = "event_ts",
    user_col: str = "user_id",
) -> dict:
    """Split events by one global UTC cutoff into future known/new learners.

    Feature construction must be performed on the chronologically ordered full
    event table before calling this function, using only strictly prior rows
    for every feature. Returned frames preserve original row indexes so
    downstream comparisons can verify event alignment.

    The train frame contains events before cutoff. Future events are separated
    into users seen before cutoff and users with no pre-cutoff history.

    This is a split primitive, not a complete temporal training workflow.
    """
    if not isinstance(df, pd.DataFrame):
        raise TypeError("df must be a pandas DataFrame")
    if timestamp_col not in df.columns or user_col not in df.columns:
        raise ValueError(
            f"df must contain {timestamp_col!r} and {user_col!r}"
        )
    if isinstance(cutoff_unix_seconds, (bool, np.bool_)):
        raise ValueError("cutoff must be a finite positive UTC Unix timestamp")
    try:
        cutoff = float(cutoff_unix_seconds)
    except (TypeError, ValueError) as exc:
        raise ValueError("cutoff must be a finite positive UTC Unix timestamp") from exc
    if not np.isfinite(cutoff) or cutoff <= 0:
        raise ValueError("cutoff must be a finite positive UTC Unix timestamp")
    if df.empty:
        raise ValueError("df must contain at least one event")
    if df[user_col].isna().any():
        raise ValueError(f"{user_col} must not contain missing values")

    timestamps = pd.to_numeric(df[timestamp_col], errors="coerce").to_numpy(
        dtype=np.float64
    )
    if not np.isfinite(timestamps).all() or (timestamps <= 0).any():
        raise ValueError(
            f"{timestamp_col} must contain finite positive Unix seconds"
        )

    work = df.copy()
    work[timestamp_col] = timestamps
    train_mask = timestamps < cutoff
    future_mask = ~train_mask
    if not train_mask.any():
        raise ValueError("cutoff leaves no training events before it")
    if not future_mask.any():
        raise ValueError("cutoff leaves no future events at or after it")

    train = work.loc[train_mask].copy()
    future = work.loc[future_mask].copy()
    train_users = pd.Index(pd.unique(train[user_col]))
    known_mask = future[user_col].isin(train_users).to_numpy()
    future_known = future.loc[known_mask].copy()
    future_unseen = future.loc[~known_mask].copy()

    def utc_iso(value: float) -> str:
        return pd.to_datetime(value, unit="s", utc=True).isoformat()

    manifest = {
        "cutoff_unix_seconds": cutoff,
        "cutoff_utc": utc_iso(cutoff),
        "timestamp_field": timestamp_col,
        "timestamp_unit": "Unix seconds (UTC)",
        "train_rows": int(len(train)),
        "future_rows": int(len(future)),
        "future_known_rows": int(len(future_known)),
        "future_unseen_rows": int(len(future_unseen)),
        "train_users": int(train[user_col].nunique()),
        "future_known_users": int(future_known[user_col].nunique()),
        "future_unseen_users": int(future_unseen[user_col].nunique()),
        "train_max_event_ts": float(train[timestamp_col].max()),
        "future_min_event_ts": float(future[timestamp_col].min()),
    }

    if manifest["train_max_event_ts"] >= cutoff:
        raise RuntimeError("temporal split invariant failed: training reaches cutoff")
    if manifest["future_min_event_ts"] < cutoff:
        raise RuntimeError("temporal split invariant failed: future precedes cutoff")
    if len(future_known) and not future_known[user_col].isin(train_users).all():
        raise RuntimeError("known-learner future split contains an unseen learner")
    if len(future_unseen) and future_unseen[user_col].isin(train_users).any():
        raise RuntimeError("unseen-learner future split overlaps training learners")
    if len(future) != len(future_known) + len(future_unseen):
        raise RuntimeError("temporal split does not account for every future event")

    return {
        "train": train,
        "future_known_users": future_known,
        "future_unseen_users": future_unseen,
        "manifest": manifest,
    }


