"""数据加载：把不同来源的复习日志统一成标准事件表。

支持两类数据源：
1. anki-revlogs-10k（通用层，跨学科卡片复习）——需 HF 授权
2. Duolingo learning traces（语言学习域，13M 条真实练习日志）——公开

统一 schema 见 src/features.py 顶部注释。
"""

from __future__ import annotations

import numpy as np
import pandas as pd

# ---------------------------------------------------------------- Duolingo


DUOLINGO_COLS = [
    "p_recall",
    "timestamp",
    "delta",
    "user_id",
    "learning_language",
    "ui_language",
    "lexeme_id",
    "lexeme_string",
    "history_seen",
    "history_correct",
    "session_seen",
    "session_correct",
]



def duolingo_session_labels(p_recall) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Map session-level lexeme correctness ratios to a strict perfect-session target.

    outcome=1 means the entire lexeme session was correct. Partial sessions are
    marked separately and receive outcome=0 only when callers explicitly retain
    them. This is not a single delayed-recall observation.
    """
    p = np.asarray(p_recall, dtype=np.float64)
    if p.ndim != 1:
        raise ValueError("p_recall must be one-dimensional")
    if not np.isfinite(p).all():
        raise ValueError("p_recall must contain only finite values")
    if ((p < 0.0) | (p > 1.0)).any():
        raise ValueError("p_recall values must be between 0 and 1")

    all_correct = p >= 0.999
    all_wrong = p <= 0.001
    partial = ~(all_correct | all_wrong)
    outcome = all_correct.astype(np.int8)
    rating = np.where(all_wrong, 1, np.where(all_correct, 3, 2)).astype(np.int8)
    return outcome, partial.astype(np.int8), rating

def load_duolingo(path: str, nrows: int | None = None, seed: int = 42,
                  max_users: int | None = None) -> pd.DataFrame:
    """读取 Duolingo learning traces 并转成标准事件表。

    字段对应关系：
        delta(秒)          -> elapsed_days（间隔）
        timestamp(unix 秒/毫秒) -> event_ts（归一化绝对 Unix 秒）与 t_days（学习者内相对天数）
        p_recall           -> strict session target（全对=1；部分正确单独标记）
        lexeme_id          -> item_id（知识点：词汇项）
        history_seen/correct -> 额外历史统计特征
    """
    df = pd.read_csv(path, usecols=DUOLINGO_COLS, nrows=nrows)

    # timestamp 混有 1e9 级与 1e12 级（毫秒）两种量纲，统一到秒
    ts = df["timestamp"].astype("float64")
    ts = np.where(ts > 1e11, ts / 1000.0, ts)
    if not np.isfinite(ts).all() or (ts <= 0).any():
        raise ValueError("timestamp must contain finite positive Unix times")
    df["timestamp"] = ts
    # Preserve absolute event time as well as the learner-relative feature clock.
    # Temporal holdouts must use this field, never t_days.
    df["event_ts"] = ts.astype(np.float64)

    if max_users is not None:
        keep = df["user_id"].drop_duplicates().iloc[:max_users]
        df = df[df["user_id"].isin(set(keep))].copy()

    df = df.sort_values(["user_id", "timestamp"], kind="mergesort").reset_index(drop=True)

    # 相对时间轴（天）
    first_ts = df.groupby("user_id")["timestamp"].transform("min")
    df["t_days"] = (df["timestamp"] - first_ts) / 86400.0

    # 间隔：delta 为该学习者对该 lexeme 上次练习至今的秒数；无历史时为 NaN/0
    delta_days = df["delta"].astype("float64") / 86400.0
    delta_days = delta_days.where(df["delta"] > 0, -1.0)  # 无历史 -> -1（与 anki 口径一致）
    df["elapsed_days"] = delta_days

    # Label meaning is deliberately session-level, not a single delayed recall:
    # outcome=1 iff this lexeme was answered perfectly throughout the session.
    p = df["p_recall"].astype("float64").to_numpy()
    outcome, is_partial, rating = duolingo_session_labels(p)
    df["p_recall_raw"] = p
    df["outcome"] = outcome
    df["is_partial"] = is_partial
    df["rating"] = rating

    # 同一会话内的重复练习（10 分钟内）不是"间隔复习"，是短时重复，需单独剔除
    df["is_short_gap"] = (df["delta"].astype("float64") < 600).astype(np.int8)

    df["item_id"] = df["lexeme_id"].astype(str)
    df["state"] = -1
    df["duration"] = np.nan

    out_cols = [
        "user_id", "item_id", "event_ts", "t_days", "rating", "outcome", "state", "duration",
        "elapsed_days", "history_seen", "history_correct",
        "session_seen", "session_correct", "learning_language",
        "p_recall_raw", "is_partial", "is_short_gap",
    ]
    return df[out_cols]


# ---------------------------------------------------------------- Anki


ANKI_COLS = ["card_id", "day_offset", "rating", "state", "duration", "elapsed_days", "elapsed_seconds"]


def load_anki_revlogs(path: str, user_id: int | None = None, nrows: int | None = None) -> pd.DataFrame:
    """读取 anki-revlogs-10k 的 revlogs（单个学习者或已合并的 parquet 目录）。"""
    if path.endswith(".parquet") or "user_id=" in path:
        df = pd.read_parquet(path, columns=ANKI_COLS)
    else:
        df = pd.read_parquet(path, columns=ANKI_COLS)
    if nrows:
        df = df.head(nrows)

    df = df.sort_values(["day_offset"], kind="mergesort").reset_index(drop=True)
    if user_id is None:
        user_id = 0
    df["user_id"] = user_id
    df["item_id"] = df["card_id"].astype(str)
    df["t_days"] = df["day_offset"].astype("float64")
    df["outcome"] = (df["rating"] > 1).astype(np.int8)  # rating==1 (again) 记为遗忘
    df["history_seen"] = np.arange(len(df), dtype=np.int32)
    df["history_correct"] = np.cumsum(df["outcome"].to_numpy()) - df["outcome"].to_numpy()
    df["learning_language"] = "anki"
    return df[["user_id", "item_id", "t_days", "rating", "outcome", "state", "duration",
               "elapsed_days", "history_seen", "history_correct", "learning_language"]]


def concat_anki_users(paths_and_ids: list[tuple[str, int]]) -> pd.DataFrame:
    """把多个学习者的 anki parquet 拼成一张表（user_id 显式传入，避免文件名解析出错）。"""
    frames = [load_anki_revlogs(p, user_id=uid) for p, uid in paths_and_ids]
    return pd.concat(frames, ignore_index=True)
