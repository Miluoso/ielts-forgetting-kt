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

import hashlib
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




def add_causal_temporal_features(
    df: pd.DataFrame,
    *,
    timestamp_col: str = "event_ts",
    user_col: str = "user_id",
    item_col: str = "item_id",
    outcome_col: str = "outcome",
    prior_strength: float = 20.0,
    windows_days: tuple[float, ...] = WINDOWS,
) -> pd.DataFrame:
    """Build calendar-time features from events strictly earlier than each row.

    Same-timestamp rows are aggregated before history construction, so tied
    events cannot read one another's labels. Windows are [t-window, t): the
    lower boundary is included and the current timestamp is excluded.

    Earlier validation/test outcomes may update features of later events only
    after they would have been observed. This is for prequential/online
    evaluation, not a frozen batch test with all future labels unavailable.

    Input order and index are preserved; df is not mutated. This helper is
    separate from learner-relative add_sequence_features().
    """
    if not isinstance(df, pd.DataFrame):
        raise TypeError("df must be a pandas DataFrame")
    required = {timestamp_col, user_col, item_col, outcome_col}
    missing = sorted(required.difference(df.columns))
    if missing:
        raise ValueError(f"df is missing required columns: {missing}")
    if df.empty:
        raise ValueError("df must contain at least one event")
    if df[user_col].isna().any() or df[item_col].isna().any():
        raise ValueError(f"{user_col} and {item_col} must not contain missing values")
    if isinstance(prior_strength, (bool, np.bool_)):
        raise ValueError("prior_strength must be finite and non-negative")
    try:
        alpha = float(prior_strength)
        windows = tuple(float(value) for value in windows_days)
    except (TypeError, ValueError) as exc:
        raise ValueError("prior_strength/windows_days are invalid") from exc
    if not np.isfinite(alpha) or alpha < 0:
        raise ValueError("prior_strength must be finite and non-negative")
    if (
        not windows
        or not np.isfinite(np.asarray(windows, dtype=np.float64)).all()
        or any(value <= 0 for value in windows)
        or len(set(windows)) != len(windows)
    ):
        raise ValueError("windows_days must contain unique, finite, positive values")

    row_col = "__causal_temporal_row_order__"
    if row_col in df.columns:
        raise ValueError(f"reserved internal column exists: {row_col}")
    feature_columns = [
        "global_events_before", "global_success_rate_before",
        "item_events_before", "item_success_rate_before",
        "user_events_before", "user_success_rate_before",
        "user_item_events_before", "user_item_success_rate_before",
        "user_item_gap_days_before",
    ]
    for days in windows:
        suffix = f"{days:g}d"
        feature_columns.extend([
            f"user_item_reps_{suffix}_before",
            f"user_item_success_rate_{suffix}_before",
        ])
    collisions = sorted(set(feature_columns).intersection(df.columns))
    if collisions:
        raise ValueError(f"output feature columns already exist: {collisions}")

    ts = pd.to_numeric(df[timestamp_col], errors="coerce").to_numpy(np.float64)
    if not np.isfinite(ts).all() or (ts <= 0).any():
        raise ValueError(f"{timestamp_col} must contain finite positive Unix seconds")
    y = pd.to_numeric(df[outcome_col], errors="coerce").to_numpy(np.float64)
    if not np.isfinite(y).all() or not np.isin(y, [0.0, 1.0]).all():
        raise ValueError(f"{outcome_col} must contain only finite binary labels")

    original_index = df.index.copy()
    work = df.copy()
    work[timestamp_col] = ts
    work[outcome_col] = y.astype(np.int8)
    work[row_col] = np.arange(len(work), dtype=np.int64)

    # Global snapshots by timestamp exclude the whole current timestamp bucket.
    global_time = (
        work.groupby(timestamp_col, as_index=False, sort=True, observed=True)
        .agg(_n=(outcome_col, "size"), _success=(outcome_col, "sum"))
        .sort_values(timestamp_col, kind="mergesort")
        .reset_index(drop=True)
    )
    global_time["global_events_before"] = (
        global_time["_n"].cumsum() - global_time["_n"]
    ).astype(np.int64)
    global_time["_success_before"] = (
        global_time["_success"].cumsum() - global_time["_success"]
    ).astype(np.int64)
    global_time["global_success_rate_before"] = np.divide(
        global_time["_success_before"].to_numpy(np.float64),
        global_time["global_events_before"].to_numpy(np.float64),
        out=np.full(len(global_time), 0.5, dtype=np.float64),
        where=global_time["global_events_before"].to_numpy() > 0,
    ).astype(np.float32)

    result = work.merge(
        global_time[[timestamp_col, "global_events_before", "global_success_rate_before"]],
        on=timestamp_col, how="left", sort=False, validate="many_to_one",
    )

    def entity_history(group_columns: list[str], prefix: str) -> pd.DataFrame:
        table = (
            work.groupby(
                group_columns + [timestamp_col],
                as_index=False, sort=False, observed=True, dropna=False,
            )
            .agg(_n=(outcome_col, "size"), _success=(outcome_col, "sum"))
        )
        table["_group_code"] = table.groupby(
            group_columns, sort=False, observed=True, dropna=False
        ).ngroup()
        table = table.sort_values(
            ["_group_code", timestamp_col], kind="mergesort"
        ).reset_index(drop=True)
        grouped = table.groupby("_group_code", sort=False)
        table[f"{prefix}_events_before"] = (
            grouped["_n"].cumsum() - table["_n"]
        ).astype(np.int64)
        table[f"_{prefix}_success_before"] = (
            grouped["_success"].cumsum() - table["_success"]
        ).astype(np.int64)
        return table

    def shrunk_rate(seen, successes, prior):
        seen = np.asarray(seen, dtype=np.float64)
        successes = np.asarray(successes, dtype=np.float64)
        prior = np.asarray(prior, dtype=np.float64)
        rate = prior.copy()
        np.divide(
            successes + alpha * prior, seen + alpha,
            out=rate, where=seen > 0,
        )
        return rate.astype(np.float32)

    def merge_features(base, table, group_columns, columns):
        keys = group_columns + [timestamp_col]
        return base.merge(
            table[keys + columns], on=keys, how="left",
            sort=False, validate="many_to_one",
        )

    item_history = entity_history([item_col], "item").merge(
        global_time[[timestamp_col, "global_success_rate_before"]],
        on=timestamp_col, how="left", sort=False, validate="many_to_one",
    )
    item_history["item_success_rate_before"] = shrunk_rate(
        item_history["item_events_before"],
        item_history["_item_success_before"],
        item_history["global_success_rate_before"],
    )
    result = merge_features(
        result, item_history, [item_col],
        ["item_events_before", "item_success_rate_before"],
    )

    user_history = entity_history([user_col], "user").merge(
        global_time[[timestamp_col, "global_success_rate_before"]],
        on=timestamp_col, how="left", sort=False, validate="many_to_one",
    )
    user_history["user_success_rate_before"] = shrunk_rate(
        user_history["user_events_before"],
        user_history["_user_success_before"],
        user_history["global_success_rate_before"],
    )
    result = merge_features(
        result, user_history, [user_col],
        ["user_events_before", "user_success_rate_before"],
    )

    ui_history = entity_history([user_col, item_col], "user_item")
    ui_group = ui_history.groupby("_group_code", sort=False)
    previous_ts = ui_group[timestamp_col].shift()
    ui_history["user_item_gap_days_before"] = (
        (ui_history[timestamp_col].to_numpy(np.float64)
         - previous_ts.to_numpy(np.float64)) / 86400.0
    )
    ui_history["user_item_gap_days_before"] = (
        ui_history["user_item_gap_days_before"].fillna(-1.0).astype(np.float32)
    )
    ui_history = ui_history.merge(
        item_history[[item_col, timestamp_col, "item_success_rate_before"]],
        on=[item_col, timestamp_col], how="left", sort=False,
        validate="many_to_one",
    )
    ui_history["user_item_success_rate_before"] = shrunk_rate(
        ui_history["user_item_events_before"],
        ui_history["_user_item_success_before"],
        ui_history["item_success_rate_before"],
    )

    # Structured (group, timestamp) search keys avoid imprecise synthetic
    # offsets between groups while keeping all window lookups vectorized.
    ui_history = ui_history.sort_values(
        ["_group_code", timestamp_col], kind="mergesort"
    ).reset_index(drop=True)
    timeline = np.empty(
        len(ui_history),
        dtype=[("group", np.int64), ("timestamp", np.float64)],
    )
    timeline["group"] = ui_history["_group_code"].to_numpy(np.int64)
    timeline["timestamp"] = ui_history[timestamp_col].to_numpy(np.float64)
    positions = np.arange(len(ui_history), dtype=np.int64)
    prefix_n = np.concatenate(([0], np.cumsum(ui_history["_n"].to_numpy(np.int64))))
    prefix_success = np.concatenate(
        ([0], np.cumsum(ui_history["_success"].to_numpy(np.int64)))
    )
    window_columns = []
    for days in windows:
        suffix = f"{days:g}d"
        query = timeline.copy()
        query["timestamp"] -= days * 86400.0
        left = np.searchsorted(timeline, query, side="left")
        counts = prefix_n[positions] - prefix_n[left]
        successes = prefix_success[positions] - prefix_success[left]
        count_col = f"user_item_reps_{suffix}_before"
        rate_col = f"user_item_success_rate_{suffix}_before"
        ui_history[count_col] = counts.astype(np.int64)
        ui_history[rate_col] = np.divide(
            successes.astype(np.float64), counts.astype(np.float64),
            out=np.full(len(counts), -1.0, dtype=np.float64),
            where=counts > 0,
        ).astype(np.float32)
        window_columns.extend([count_col, rate_col])

    result = merge_features(
        result, ui_history, [user_col, item_col],
        [
            "user_item_events_before",
            "user_item_success_rate_before",
            "user_item_gap_days_before",
            *window_columns,
        ],
    )
    result = result.sort_values(row_col, kind="mergesort").drop(columns=[row_col])
    result.index = original_index
    return result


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




def prepare_calendar_time_evaluation(
    df: pd.DataFrame,
    validation_cutoff_unix_seconds: float,
    test_cutoff_unix_seconds: float,
    *,
    test_end_cutoff_unix_seconds: float | None = None,
    timestamp_col: str = "event_ts",
    user_col: str = "user_id",
    item_col: str = "item_id",
    outcome_col: str = "outcome",
    prior_strength: float = 20.0,
    windows_days: tuple[float, ...] = WINDOWS,
    evaluation_mask: np.ndarray | pd.Series | None = None,
    require_prior_user_item_event: bool = False,
    elapsed_days_col: str = "elapsed_days",
) -> dict:
    """Build causal features and a train/validation/future-test partition.

    Training events occur strictly before the validation cutoff. Validation
    events occupy [validation_cutoff, test_cutoff), and final test events occur
    at or after test_cutoff. Validation and test are each split into learners
    seen before their respective cutoff and learners not seen before it.

    Consequently, a learner first appearing during validation is a known
    learner by the final test period. Features are built once in chronological
    time using strictly earlier outcomes; evaluation must retain this
    prequential/online interpretation.

    The manifest contains order-invariant hashes of the full history input,
    selected evaluation population, and every partition. The optional boolean
    evaluation_mask filters rows only after causal features are built, so
    excluded earlier events can still provide legitimate history. An optional
    test-end cutoff bounds the final test cohort for non-overlapping rolling windows.
    require_prior_user_item_event additionally restricts targets to events
    with a strictly earlier same-learner/same-item timestamp and non-negative
    elapsed_days. This avoids row-order leakage for tied timestamps. This
    helper does not train a model or choose a checkpoint.
    """
    if not isinstance(df, pd.DataFrame):
        raise TypeError("df must be a pandas DataFrame")
    if df.empty:
        raise ValueError("df must contain at least one event")
    if isinstance(validation_cutoff_unix_seconds, (bool, np.bool_)) or isinstance(
        test_cutoff_unix_seconds, (bool, np.bool_)
    ) or isinstance(test_end_cutoff_unix_seconds, (bool, np.bool_)):
        raise ValueError("cutoffs must be finite positive UTC Unix timestamps")
    try:
        validation_cutoff = float(validation_cutoff_unix_seconds)
        test_cutoff = float(test_cutoff_unix_seconds)
        test_end_cutoff = (
            None if test_end_cutoff_unix_seconds is None
            else float(test_end_cutoff_unix_seconds)
        )
    except (TypeError, ValueError) as exc:
        raise ValueError("cutoffs must be finite positive UTC Unix timestamps") from exc
    if (
        not np.isfinite(validation_cutoff)
        or not np.isfinite(test_cutoff)
        or validation_cutoff <= 0
        or test_cutoff <= 0
    ):
        raise ValueError("cutoffs must be finite positive UTC Unix timestamps")
    if validation_cutoff >= test_cutoff:
        raise ValueError("validation cutoff must be earlier than test cutoff")
    if test_end_cutoff is not None and (
        not np.isfinite(test_end_cutoff) or test_end_cutoff <= test_cutoff
    ):
        raise ValueError("test end cutoff must be finite and later than test cutoff")

    featured = add_causal_temporal_features(
        df,
        timestamp_col=timestamp_col,
        user_col=user_col,
        item_col=item_col,
        outcome_col=outcome_col,
        prior_strength=prior_strength,
        windows_days=windows_days,
    )
    if not isinstance(require_prior_user_item_event, (bool, np.bool_)):
        raise ValueError("require_prior_user_item_event must be boolean")
    if require_prior_user_item_event:
        if elapsed_days_col not in featured.columns:
            raise ValueError(
                f"{elapsed_days_col!r} is required when filtering review events"
            )
        elapsed = pd.to_numeric(
            featured[elapsed_days_col], errors="coerce"
        ).to_numpy(dtype=np.float64)
        population_mask = (
            (featured["user_item_events_before"].to_numpy(dtype=np.int64) > 0)
            & np.isfinite(elapsed)
            & (elapsed >= 0)
        )
        population_filter = (
            "strict_prior_same_user_item_timestamp_and_nonnegative_elapsed_days"
        )
    else:
        population_mask = np.ones(len(featured), dtype=bool)
        population_filter = "all_history_events"
    if evaluation_mask is not None:
        if isinstance(evaluation_mask, pd.Series):
            if not evaluation_mask.index.equals(df.index):
                raise ValueError("evaluation_mask Series index must match df index")
            if evaluation_mask.isna().any():
                raise ValueError("evaluation_mask must not contain missing values")
            raw_mask = evaluation_mask.to_numpy()
        else:
            raw_mask = np.asarray(evaluation_mask)
        if raw_mask.ndim != 1 or len(raw_mask) != len(featured):
            raise ValueError("evaluation_mask must be one-dimensional and match df length")
        if raw_mask.dtype.kind != "b":
            raise ValueError("evaluation_mask must contain boolean values only")
        population_mask = population_mask & raw_mask.astype(bool, copy=False)
        population_filter += "+caller_supplied_boolean_mask_after_history_features"
    if test_end_cutoff is not None:
        all_timestamps = pd.to_numeric(
            featured[timestamp_col], errors="coerce"
        ).to_numpy(dtype=np.float64)
        population_mask = population_mask & np.isfinite(all_timestamps) & (
            all_timestamps < test_end_cutoff
        )
        population_filter += "+before_test_end_cutoff"
    if not population_mask.any():
        raise ValueError("evaluation filters select no evaluation events")
    population = featured.loc[population_mask].copy()
    # Learner-known status is based on the complete history stream, not only
    # modelable target rows. A first-contact event may be excluded as a target
    # while still making the learner known for a later review prediction.
    outer = split_by_calendar_time(
        featured, test_cutoff, timestamp_col=timestamp_col, user_col=user_col
    )
    inner = split_by_calendar_time(
        outer["train"], validation_cutoff,
        timestamp_col=timestamp_col, user_col=user_col,
    )

    timestamps = pd.to_numeric(
        population[timestamp_col], errors="coerce"
    ).to_numpy(dtype=np.float64)
    train = population.loc[timestamps < validation_cutoff].copy()
    validation = population.loc[
        (timestamps >= validation_cutoff) & (timestamps < test_cutoff)
    ].copy()
    test = population.loc[timestamps >= test_cutoff].copy()
    if train.empty or validation.empty or test.empty:
        raise ValueError(
            "evaluation target filter must leave non-empty train, validation, and test windows"
        )

    validation_seen_users = pd.Index(pd.unique(inner["train"][user_col]))
    test_seen_users = pd.Index(pd.unique(outer["train"][user_col]))
    validation_known = validation.loc[
        validation[user_col].isin(validation_seen_users)
    ].copy()
    validation_unseen = validation.loc[
        ~validation[user_col].isin(validation_seen_users)
    ].copy()
    test_known = test.loc[test[user_col].isin(test_seen_users)].copy()
    test_unseen = test.loc[~test[user_col].isin(test_seen_users)].copy()

    def utc_iso(value: float) -> str:
        return pd.to_datetime(value, unit="s", utc=True).isoformat()

    hash_columns = [user_col, item_col, timestamp_col, outcome_col]

    def stable_hash(values: np.ndarray) -> str:
        ordered = np.sort(np.asarray(values, dtype=np.uint64))
        return hashlib.sha256(ordered.tobytes()).hexdigest()

    def partition_summary(frame: pd.DataFrame) -> dict:
        row_hashes = pd.util.hash_pandas_object(
            frame[hash_columns], index=False, categorize=True
        ).to_numpy(dtype=np.uint64)
        user_values = pd.Series(pd.unique(frame[user_col]))
        user_hashes = pd.util.hash_pandas_object(
            user_values, index=False, categorize=True
        ).to_numpy(dtype=np.uint64)
        if len(frame):
            event_times = pd.to_numeric(
                frame[timestamp_col], errors="coerce"
            ).to_numpy(dtype=np.float64)
            positive = int((frame[outcome_col] == 1).sum())
            negative = int((frame[outcome_col] == 0).sum())
            start_ts = float(event_times.min())
            end_ts = float(event_times.max())
        else:
            positive = negative = 0
            start_ts = end_ts = None
        return {
            "event_rows": int(len(frame)),
            "learner_count": int(frame[user_col].nunique()),
            "positive_events": positive,
            "negative_events": negative,
            "min_event_ts": start_ts,
            "max_event_ts": end_ts,
            "row_sha256": stable_hash(row_hashes),
            "learner_set_sha256": stable_hash(user_hashes),
        }

    partitions = {
        "train": train,
        "validation": validation,
        "validation_known_users": validation_known,
        "validation_unseen_users": validation_unseen,
        "test": test,
        "test_known_users": test_known,
        "test_unseen_users": test_unseen,
    }
    summaries = {
        "history_input": partition_summary(featured),
        "input": partition_summary(population),
        **{name: partition_summary(frame) for name, frame in partitions.items()},
    }

    if len(train) + len(validation) + len(test) != len(population):
        raise RuntimeError("train/validation/test do not account for every event")
    if len(validation_known) + len(validation_unseen) != len(validation):
        raise RuntimeError("validation cohorts do not account for every validation event")
    if len(test_known) + len(test_unseen) != len(test):
        raise RuntimeError("test cohorts do not account for every test event")
    if summaries["train"]["max_event_ts"] >= validation_cutoff:
        raise RuntimeError("training events reach or exceed validation cutoff")
    if summaries["validation"]["min_event_ts"] < validation_cutoff or (
        summaries["validation"]["max_event_ts"] >= test_cutoff
    ):
        raise RuntimeError("validation events are outside the declared time window")
    if summaries["test"]["min_event_ts"] < test_cutoff:
        raise RuntimeError("test events precede the declared test cutoff")

    pre_validation_users = pd.Index(pd.unique(inner["train"][user_col]))
    pre_test_users = pd.Index(pd.unique(outer["train"][user_col]))
    if len(validation_known) and not validation_known[user_col].isin(pre_validation_users).all():
        raise RuntimeError("validation-known cohort contains a learner absent from pre-validation history")
    if len(validation_unseen) and validation_unseen[user_col].isin(pre_validation_users).any():
        raise RuntimeError("validation-unseen cohort overlaps pre-validation history")
    if len(test_known) and not test_known[user_col].isin(pre_test_users).all():
        raise RuntimeError("test-known cohort contains a learner absent before test cutoff")
    if len(test_unseen) and test_unseen[user_col].isin(pre_test_users).any():
        raise RuntimeError("test-unseen cohort overlaps all pre-test learners")

    manifest = {
        "protocol": "calendar_time_prequential_v1",
        "timestamp_field": timestamp_col,
        "timestamp_unit": "Unix seconds (UTC)",
        "validation_cutoff_unix_seconds": validation_cutoff,
        "validation_cutoff_utc": utc_iso(validation_cutoff),
        "test_cutoff_unix_seconds": test_cutoff,
        "test_cutoff_utc": utc_iso(test_cutoff),
        "test_end_cutoff_unix_seconds": test_end_cutoff,
        "test_end_cutoff_utc": utc_iso(test_end_cutoff) if test_end_cutoff is not None else None,
        "event_hash_fields": hash_columns,
        "feature_builder": "add_causal_temporal_features",
        "feature_prior_strength": float(prior_strength),
        "feature_windows_days": [float(value) for value in windows_days],
        "evaluation_population_filter": population_filter,
        "evaluation_population_rows": int(len(population)),
        "history_input_rows": int(len(featured)),
        "same_timestamp_policy": "aggregate and exclude the entire current timestamp",
        "evaluation_semantics": "prequential; earlier observed validation/test outcomes may update later-event features",
        "partitions": summaries,
    }
    return {
        **partitions,
        "manifest": manifest,
    }

