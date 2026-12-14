"""原文脱敏：证据总线只存指纹，不存句子与答案原文。

目录政策：不为日志保存与判断无关的数据，不构建用户档案。
指纹用于同一条目/同一答案的去重与关联，不能还原为原文。
"""
from __future__ import annotations

import hashlib

FP_LEN = 16


def fingerprint(text: str) -> str:
    """返回 SHA-256 前 16 位十六进制指纹；空串返回空串。"""
    s = (text or "").strip()
    if not s:
        return ""
    return hashlib.sha256(s.encode("utf-8")).hexdigest()[:FP_LEN]
