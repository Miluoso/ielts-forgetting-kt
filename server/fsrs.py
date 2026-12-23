"""FSRS-5 core with explicit product adaptations.

The 19 base weights and D/S/R equations are FSRS-5. This product additionally
uses a category-scaled initial-stability prior and maps fractional intervals
under one day to the FSRS-5 short-term update. The latter is a continuous-time
product convention, not the canonical elapsedDays == 0 API contract.
"""
from __future__ import annotations

import math

W = [0.40255, 1.18385, 3.173, 15.69105, 7.1949, 0.5345, 1.4604, 0.0046, 1.54575,
     0.1192, 1.01925, 1.9395, 0.11, 0.29605, 2.2698, 0.2315, 2.9898, 0.51655, 0.6621]
F = 19 / 81
C = -0.5
TARGET = 0.90
S_MIN = 0.01
S_MAX = 36_500.0


def clamp_d(d: float) -> float:
    return min(10.0, max(1.0, d))


def _w(w=None):
    return W if w is None else w


def d0(g: int, w=None) -> float:
    w = _w(w)
    return clamp_d(w[4] - math.exp(w[5] * (g - 1)) + 1)


def s0(g: int, cat_seed: float = 0.0, w=None) -> float:
    w = _w(w)
    return min(100.0, w[g - 1] * (1.0 + 0.12 * cat_seed))


def R(t: float, s: float) -> float:
    """可提取性；t 单位天。对应前端 fsR。"""
    if not s or s <= 0:
        return 0.0
    b = 1 + F * (max(0.0, t) / s)
    return min(1.0, pow(b, C)) if b > 0 else 0.0


def interval(s: float) -> int:
    return max(1, min(36500, int(round((s / F) * (pow(TARGET, 1 / C) - 1)))))


def next_d(d: float, g: int, w=None) -> float:
    w = _w(w)
    de = -w[6] * (g - 3)
    dp = d + de * ((10 - d) / 9)
    return clamp_d(w[7] * d0(4, w) + (1 - w[7]) * dp)


def next_s(d: float, s: float, r: float, g: int, w=None) -> float:
    w = _w(w)
    td = 11 - d
    ts = pow(s, -w[9])
    tr = math.exp(w[10] * (1 - r)) - 1
    h = w[15] if g == 2 else 1
    b = w[16] if g == 4 else 1
    return min(S_MAX, max(S_MIN, s * (1 + td * ts * tr * h * b * math.exp(w[8]))))


def forget_s(d: float, s: float, r: float, w=None) -> float:
    w = _w(w)
    raw = w[11] * pow(d, -w[12]) * (pow(s + 1, w[13]) - 1) * math.exp(w[14] * (1 - r))
    # With short-term updates enabled, FSRS-5 also caps post-lapse stability
    # at the previous S multiplied by exp(-w17*w18).
    short_term_cap = s * math.exp(-w[17] * w[18])
    return min(S_MAX, max(S_MIN, min(short_term_cap, raw)))


def same_day_s(s: float, g: int, w=None) -> float:
    """FSRS-5 grade-dependent short-term stability update."""
    w = _w(w)
    updated = s * math.exp(w[17] * (g - 3 + w[18]))
    return min(S_MAX, max(S_MIN, updated))


def step(state: dict | None, g: int, t: float = 0.0, cat_seed: float = 0.0, w=None) -> dict:
    """推进一次记忆状态。g 为 1..4（FSRS），与前端 fsNext 一致。可传入候选权重 w。"""
    w = _w(w)
    if state is None or state.get("s") is None:
        s, d = s0(g, cat_seed, w), d0(g, w)
        return {"s": s, "d": d, "iv": interval(s), "r": 1.0}
    s, d = state["s"], state["d"]
    elapsed = max(0.0, float(t))
    r = R(elapsed, s)
    # Canonical FSRS-5 activates this branch at elapsedDays == 0.
    # This app stores fractional days, so intervals shorter than one full day
    # are treated as its explicit continuous-time short-term extension.
    if elapsed < 1.0:
        s = same_day_s(s, g, w)
    else:
        s = forget_s(d, s, r, w) if g == 1 else next_s(d, s, r, g, w)
    d = next_d(d, g, w)
    return {"s": s, "d": d, "iv": interval(s), "r": r}
