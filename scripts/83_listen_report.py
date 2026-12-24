"""83 听力报告：读取备份 JSON 里的 kt_listen_v1，汇总体检/部分听写/首听命中/错因标签。

用法：
    python scripts/83_listen_report.py --file ielts-forgetting-kt-2026-12-24.json
    python scripts/83_listen_report.py --listen kt_listen_v1.json

说明：听力数据只存在本机浏览器（kt_listen_v1），不进证据账本、不进 FSRS。
导出方式：设置面板「导出备份」→ 得到 JSON 文件。本脚本只读本地文件，不联网。
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

TAGS = ["连读", "弱读", "吞音", "同化缩读", "生词"]


def load_listen(path: Path) -> dict:
    raw = json.loads(path.read_text(encoding="utf-8"))
    if isinstance(raw, dict) and "data" in raw and isinstance(raw["data"], dict):
        value = raw["data"].get("kt_listen_v1")
        if isinstance(value, str):
            raw = json.loads(value)
        else:
            raw = value
    if not isinstance(raw, dict):
        raise SystemExit("kt_listen_v1 not found or invalid")
    att = raw.get("att")
    if not isinstance(att, list):
        att = []
    return {"att": att, "lastNote": raw.get("lastNote")}


def _rate(ok: int, n: int) -> float | None:
    return round(ok / n, 4) if n else None


def build_report(data: dict) -> dict:
    att = data.get("att") or []
    diag: dict[str, dict] = {t: {"n": 0, "ok": 0} for t in TAGS}
    partial_n = 0
    hit = total = 0
    first_n = first_hit = 0
    tags: dict[str, int] = {}
    replays: dict[str, int] = {}
    days: dict[str, int] = {}
    for a in att:
        if not isinstance(a, dict):
            continue
        if isinstance(a.get("t"), (int, float)):
            day = dt.datetime.fromtimestamp(a["t"] / 1000.0).strftime("%Y-%m-%d")
            days[day] = days.get(day, 0) + 1
        r = a.get("replays")
        if isinstance(r, int):
            replays[str(r)] = replays.get(str(r), 0) + 1
        if a.get("mode") == "diag":
            t = a.get("tag") if a.get("tag") in diag else None
            if t is None:
                continue
            diag[t]["n"] += 1
            if a.get("ok") is True:
                diag[t]["ok"] += 1
            if isinstance(a.get("first"), bool):
                first_n += 1
                first_hit += 1 if a["first"] else 0
        elif a.get("mode") == "partial":
            partial_n += 1
            h = a.get("hit") if isinstance(a.get("hit"), int) else 0
            tt = a.get("total") if isinstance(a.get("total"), int) else 0
            hit += h
            total += tt
            for tag in a.get("tags") or []:
                if isinstance(tag, str):
                    tags[tag] = tags.get(tag, 0) + 1
            if isinstance(a.get("first"), bool):
                first_n += 1
                first_hit += 1 if a["first"] else 0
    diag_out = {}
    for t in TAGS:
        s = diag[t]
        diag_out[t] = {"n": s["n"], "ok": s["ok"], "rate": _rate(s["ok"], s["n"])}
    return {
        "status": "ok" if att else "insufficient_data",
        "n_attempts": len(att),
        "diag": diag_out,
        "partial": {"n": partial_n, "hit": hit, "total": total, "rate": _rate(hit, total)},
        "first_listen": {"n": first_n, "hit": first_hit, "rate": _rate(first_hit, first_n)},
        "error_tags": tags,
        "replays": replays,
        "days_active": len(days),
        "last_note": data.get("lastNote") or None,
    }


def render_md(rep: dict) -> str:
    if rep["status"] != "ok":
        return "# 听力报告\n\n暂无听力记录（kt_listen_v1 为空）。\n"
    lines = ["# 听力报告", ""]
    lines.append(f"- 记录条数：{rep['n_attempts']} · 活跃天数：{rep['days_active']}")
    p = rep["partial"]
    lines.append(f"- 部分听写：{p['n']} 句 · 填对 {p['hit']}/{p['total']} 空 · 空命中率 {p['rate']}")
    f = rep["first_listen"]
    lines.append(f"- 首听命中：{f['hit']}/{f['n']}（{f['rate']}）")
    lines += ["", "## 听辨体检（五类）", "", "| 类别 | 正确 | 总数 | 正确率 |", "|---|---|---|---|"]
    for t in TAGS:
        d = rep["diag"][t]
        lines.append(f"| {t} | {d['ok']} | {d['n']} | {d['rate'] if d['rate'] is not None else '—'} |")
    if rep["error_tags"]:
        lines += ["", "## 错因标签", ""]
        for k, v in sorted(rep["error_tags"].items(), key=lambda kv: -kv[1]):
            lines.append(f"- {k}: {v}")
    if rep["last_note"]:
        lines += ["", f"- 上次复盘：最弱 {rep['last_note'].get('weak', '—')}"]
    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="83 听力报告（读取备份 JSON 中的 kt_listen_v1）")
    ap.add_argument("--file", required=True, help="完整备份 JSON 或 kt_listen_v1 JSON")
    ap.add_argument("--out", default="", help="可选：写入结果 JSON 路径")
    args = ap.parse_args(argv)
    data = load_listen(Path(args.file))
    rep = build_report(data)
    md = render_md(rep)
    print(md)
    if args.out:
        out = Path(args.out)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(rep, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"[saved] {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
