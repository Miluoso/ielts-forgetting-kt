"""Create an atomic, integrity-checked backup of the local evidence database."""

from __future__ import annotations

import argparse
import json

from server.evidence_bus import backup_database


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--destination",
        required=True,
        help="destination SQLite file; parent directories are created if needed",
    )
    args = parser.parse_args()
    result = backup_database(args.destination)
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
