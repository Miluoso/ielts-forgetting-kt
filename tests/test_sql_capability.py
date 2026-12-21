from __future__ import annotations

import importlib
import importlib.util
import sqlite3
import tempfile
import shutil
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location("sql_demos", ROOT / "scripts" / "70_sql_demos.py")
sql_demos = importlib.util.module_from_spec(SPEC)
assert SPEC.loader is not None
SPEC.loader.exec_module(sql_demos)

REQUIRED_QUERIES = (
    "event_distribution",
    "cost_summary",
    "rep_gap_days",
    "latest_state",
    "cumulative_reps",
    "payload_cat_seed",
    "daily_cost",
    "grade_pivot",
    "replay_rows",
)


class SqlCapabilityTest(unittest.TestCase):
    def test_query_file_covers_all_blocks(self) -> None:
        queries = sql_demos.load_queries()
        for name in REQUIRED_QUERIES:
            self.assertIn(name, queries)
            body = "\n".join(
                line for line in queries[name].splitlines() if not line.lstrip().startswith("--")
            ).strip().upper()
            self.assertTrue(body.startswith(("SELECT", "WITH")), name)

    def test_sql_results_match_python_paths(self) -> None:
        bus = importlib.import_module("server.evidence_bus")
        original = bus.DB_PATH
        tmp = Path(tempfile.mkdtemp(prefix="sql-capability-"))
        try:
            db_path = tmp / "evidence.sqlite3"
            sql_demos.seed(db_path, bus)
            conn = sqlite3.connect(str(db_path))
            conn.row_factory = sqlite3.Row
            try:
                rows, plan = sql_demos.compare(conn, sql_demos.load_queries(), bus)
            finally:
                conn.close()
        finally:
            bus.DB_PATH = original
            shutil.rmtree(tmp, ignore_errors=True)

        for name, sql_value, py_value, ok in rows:
            self.assertTrue(ok, f"{name}: SQL={sql_value} Python={py_value}")
        self.assertTrue(any("ix_ev_user_item" in line for line in plan), plan)


if __name__ == "__main__":
    unittest.main()
