"""Restore a verified local evidence database after stopping the optional backend."""

from __future__ import annotations

import argparse
import json

from server.evidence_bus import restore_database


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", required=True, help="verified SQLite backup file")
    parser.add_argument(
        "--safety-backup",
        required=True,
        help="where to write a fresh backup of the current live database before restore",
    )
    parser.add_argument(
        "--confirm-backend-stopped",
        action="store_true",
        required=True,
        help="required confirmation that the local API/backend has been stopped",
    )
    args = parser.parse_args()
    result = restore_database(
        args.source,
        args.safety_backup,
        backend_stopped=args.confirm_backend_stopped,
    )
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
