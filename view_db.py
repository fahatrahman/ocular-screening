"""Quick terminal viewer for data/app.db -- no extra packages needed.

Usage (run from inside the webapp folder, with the venv active):
    python view_db.py            # shows the users table
    python view_db.py scans      # shows the scans table
"""
import sqlite3
import sys

DB_PATH = "data/app.db"
MAX_COL_WIDTH = 40  # long values (paths, JSON blobs) get truncated so rows don't wrap


def print_table(table: str):
    con = sqlite3.connect(DB_PATH)
    cur = con.cursor()
    try:
        cur.execute(f"SELECT * FROM {table}")
    except sqlite3.OperationalError as exc:
        print(f"Error: {exc}")
        print("Available tables:", [r[0] for r in con.execute(
            "SELECT name FROM sqlite_master WHERE type='table'")])
        return

    rows = cur.fetchall()
    cols = [d[0] for d in cur.description]

    if not rows:
        print(f"'{table}' has no rows yet.")
        return

    def clip(v):
        s = "" if v is None else str(v)
        return s if len(s) <= MAX_COL_WIDTH else s[: MAX_COL_WIDTH - 3] + "..."

    str_rows = [[clip(v) for v in row] for row in rows]
    widths = [len(c) for c in cols]
    for row in str_rows:
        for i, val in enumerate(row):
            widths[i] = max(widths[i], len(val))

    def fmt(vals):
        return " | ".join(v.ljust(widths[i]) for i, v in enumerate(vals))

    print(fmt(cols))
    print("-+-".join("-" * w for w in widths))
    for row in str_rows:
        print(fmt(row))
    print(f"\n({len(rows)} row{'s' if len(rows) != 1 else ''} in '{table}')")


if __name__ == "__main__":
    table_name = sys.argv[1] if len(sys.argv) > 1 else "users"
    print_table(table_name)
