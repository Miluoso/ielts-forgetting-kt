"""75 日常汇总：把导出的抽查 JSON 收进账本，并对每个学习者跑 71/72/73。

用法：
    python scripts/75_daily_report.py                       # 扫描下载目录里的 ielts-probe-*.json
    python scripts/75_daily_report.py --dir D:\\exports
    python scripts/75_daily_report.py --file ielts-probe-20261224-0930.json --user <uid>
    python scripts/75_daily_report.py --user default        # 不导入，只看账本现状

流程：
    1. 用与 scripts/74 相同的规则把导出文件写进本机账本（按 event_key 幂等）；
    2. 对涉及的 user_id 依次调用 71（回忆率/完成率）、72（权重校准）、73（试验两臂）；
    3. 汇总写入 results/daily_report.json，并在终端打印摘要。
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import os
import sqlite3
import subprocess
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
for _p in (ROOT / ".pydeps", ROOT):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

SCRIPTS = ROOT / "scripts"


def _load(name: str, filename: str):
    spec = importlib.util.spec_from_file_location(name, SCRIPTS / filename)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


def find_exports(folder: Path) -> list[Path]:
    if not folder.is_dir():
        return []
    files = [p for p in folder.glob("ielts-probe-*.json") if p.is_file()]
    return sorted(files, key=lambda p: p.stat().st_mtime, reverse=True)


def ingest_files(files: list[Path], db_path: Path) -> list[dict]:
    os.environ["EVIDENCE_DB_PATH"] = str(db_path)
    from server import evidence_bus

    evidence_bus.DB_PATH = db_path
    evidence_bus.init_db()
    ingest = _load("ingest74", "74_ingest_probe_export.py")
    out = []
    for path in files:
        try:
            export = ingest.load_export(path)
        except Exception as exc:  # noqa: BLE001 - 跳过损坏文件并记录原因
            out.append({"file": path.name, "status": "skipped", "reason": str(exc)})
            continue
        user_id = str(export.get("uid") or "")
        if not ingest.UID_RE.fullmatch(user_id):
            out.append({"file": path.name, "status": "skipped", "reason": "bad uid"})
            continue
        events = ingest.build_events(export, user_id)
        result = ingest.ingest(events, user_id)
        out.append({"file": path.name, "status": "ok", "user": user_id,
                    "events": len(events), **result})
    return out


def users_in_db(db_path: Path) -> list[str]:
    if not db_path.is_file():
        return []
    conn = sqlite3.connect(str(db_path))
    try:
        rows = conn.execute("SELECT DISTINCT user_id FROM events ORDER BY user_id").fetchall()
    finally:
        conn.close()
    return [r[0] for r in rows]


def run_script(name: str, args: list[str], timeout: int = 600) -> dict:
    env = dict(os.environ, PYTHONUTF8="1")
    proc = subprocess.run([sys.executable, str(SCRIPTS / name), *args],
                          capture_output=True, text=True, env=env, timeout=timeout)
    return {"code": proc.returncode, "tail": (proc.stdout or "").strip().splitlines()[-1:]}


def summarize_user(db_path: Path, user_id: str) -> dict:
    with tempfile.TemporaryDirectory() as tmp:
        out = {n: os.path.join(tmp, f"{n}.json") for n in (71, 72, 73)}
        runs = {
            71: run_script("71_retention_report.py",
                           ["--db", str(db_path), "--user", user_id, "--out", out[71]]),
            72: run_script("72_calibrate_fsrs.py",
                           ["--db", str(db_path), "--user", user_id, "--out", out[72]]),
            73: run_script("73_trial_eval.py",
                           ["--db", str(db_path), "--user", user_id, "--perm", "2000",
                            "--out", out[73]]),
        }
        data = {}
        for n, path in out.items():
            try:
                data[n] = json.loads(Path(path).read_text(encoding="utf-8"))
            except (OSError, ValueError):
                data[n] = {"status": "error"}
    r71, r72, r73 = data[71], data[72], data[73]
    return {
        "user": user_id,
        "probes": r71.get("probes_usable"),
        "recall": r71.get("recall"),
        "recall_ci95": r71.get("recall_ci95"),
        "word_hit_rate": r71.get("word_hit_rate"),
        "completion": (r71.get("completion") or {}).get("completion"),
        "retention_status": r71.get("status"),
        "reviews": r72.get("n_reviews"),
        "calibration": {"status": r72.get("status"), "accepted": r72.get("accepted"),
                        "logloss_delta": r72.get("eval_logloss_delta"),
                        "ci95": r72.get("eval_logloss_delta_ci95")},
        "trial": {"status": r73.get("status"), "decision": r73.get("decision"),
                  "diff": r73.get("diff_fixed_minus_fsrs"),
                  "p": r73.get("permutation_p"), "mde_pp": r73.get("mde_pp"),
                  "fixed": r73.get("fixed"), "fsrs": r73.get("fsrs")},
        "runs": {str(k): v["code"] for k, v in runs.items()},
    }


def main() -> int:
    default_dirs = [Path.home() / "Downloads"]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dir", action="append", default=[],
                        help="扫描目录（可重复；默认用户下载目录）")
    parser.add_argument("--file", action="append", default=[],
                        help="指定导出文件（可重复）")
    parser.add_argument("--db", default=os.environ.get("EVIDENCE_DB_PATH", ""))
    parser.add_argument("--user", action="append", default=[],
                        help="只汇总这些 user_id（可重复；默认取导出文件里的 uid）")
    parser.add_argument("--out", default=str(ROOT / "results" / "daily_report.json"))
    args = parser.parse_args()

    db_path = Path(args.db).expanduser() if args.db else ROOT / "server" / "evidence.sqlite3"

    files: list[Path] = []
    if args.file:
        files = [Path(f).expanduser() for f in args.file]
    else:
        for folder in (Path(d).expanduser() for d in (args.dir or default_dirs)):
            files.extend(find_exports(folder))
    files = [f for f in files if f.is_file()]

    ingested = ingest_files(files, db_path) if files else []
    uids = list(args.user)
    if not uids:
        uids = sorted({entry["user"] for entry in ingested
                       if entry.get("status") == "ok" and entry.get("user")})
    if not uids and args.user:
        uids = list(args.user)
    if not uids and not files:
        uids = users_in_db(db_path)

    summaries = [summarize_user(db_path, uid) for uid in uids]
    report = {"generated_at": int(time.time() * 1000), "db": str(db_path),
              "ingested": ingested, "users": summaries}
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    for entry in ingested:
        if entry["status"] == "ok":
            print(f"[ingest] {entry['file']}: 新增 {entry['created']} 重复 {entry['duplicates']}")
        else:
            print(f"[ingest] {entry['file']}: 跳过（{entry['reason']}）")
    if not summaries:
        print("没有可汇总的 user_id（先导出一次抽查数据，或用 --user 指定）。")
    for row in summaries:
        cal = row["calibration"]
        trial = row["trial"]
        print(f"{row['user']}: 抽查 {row['probes'] or 0} 条，回忆率 "
              f"{row['recall'] if row['recall'] is not None else '-'}，"
              f"词命中率 {row['word_hit_rate']}，完成率 {row['completion']}")
        print(f"  校准 {cal['status']}，accepted={cal['accepted']}，"
              f"Δlogloss={cal['logloss_delta']}")
        print(f"  试验 {trial['status']}，decision={trial['decision']}，"
              f"diff={trial['diff']}，p={trial['p']}，MDE={trial['mde_pp']}pp")
    print(f"[saved] {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
