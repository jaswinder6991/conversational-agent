"""1 Hz sampler: what Postgres and the app server are doing during a run.

    .venv/bin/python -m loadtest.sample results/baseline.csv

Runs until interrupted. Keep it going for a minute *after* the load stops —
the shape of the tail is the answer to "are connections released or leaked",
and a plateau that drains looks nothing like one that doesn't.

Columns, and why each is here:

* `active` / `idle` / `idle_in_transaction` — `pg_stat_activity` grouped by
  state. `idle` is the whole story of this experiment: a connection held open
  across a four-second model call is idle for essentially all of it, so this
  number is the count of connections the app is holding hostage to network
  latency rather than using.
* `max_idle_secs` — how long the oldest idle connection has been sitting there.
* `sessions` / `sessions_delta` — `pg_stat_database.sessions` is cumulative
  (Postgres 14+), so the delta is connection *churn* per second: how many
  connect/authenticate handshakes the app is paying for. Pooling should drive
  this to zero.
* `threads` / `fds` / `rss_mb` — the app process. asgiref builds a fresh
  single-worker `ThreadPoolExecutor` per request context, so thread count
  tracks in-flight requests, and every turn constructs two `AsyncOpenAI`
  clients with their own connection pools, so file descriptors are worth
  watching too.

Deliberately a CSV and a script rather than Prometheus and Grafana: one run is
a few minutes long and the question is a before/after comparison, not an
operational time series.
"""

from __future__ import annotations

import csv
import os
import sys
import time
from datetime import datetime, timezone

import psutil
import psycopg

DB_NAME = os.environ.get("POSTGRES_DB", "employee_return")
DSN = (
    f"host={os.environ.get('POSTGRES_HOST', 'localhost')} "
    f"port={os.environ.get('POSTGRES_PORT', '5432')} "
    f"dbname={DB_NAME} "
    f"user={os.environ.get('POSTGRES_USER', 'employee_return')} "
    f"password={os.environ.get('POSTGRES_PASSWORD', 'employee_return')}"
)

# Excludes this sampler's own backend, which would otherwise show up as a
# permanently `active` connection and inflate every reading by one.
STATE_QUERY = """
SELECT state, count(*), COALESCE(max(EXTRACT(EPOCH FROM (now() - state_change))), 0)
FROM pg_stat_activity
WHERE datname = %s AND pid <> pg_backend_pid()
GROUP BY state
"""

SESSIONS_QUERY = "SELECT sessions FROM pg_stat_database WHERE datname = %s"

COLUMNS = [
    "ts",
    "elapsed",
    "active",
    "idle",
    "idle_in_transaction",
    "total",
    "max_idle_secs",
    "sessions",
    "sessions_delta",
    "threads",
    "fds",
    "rss_mb",
    "cpu_pct",
]


def find_app_process() -> psutil.Process | None:
    """The uvicorn serving the Django app — not the mock, which runs the same
    interpreter and would otherwise match.

    The interpreter check is not decoration: the shell that launched uvicorn
    carries the identical string in its own cmdline, and matching it yields a
    process with one thread and five file descriptors that looks plausible in
    a CSV and means nothing."""
    for process in psutil.process_iter(["name", "cmdline"]):
        cmdline = process.info["cmdline"] or []
        if "python" not in (process.info["name"] or "").lower():
            continue
        if "uvicorn" in cmdline and "config.asgi:application" in cmdline:
            return process
    return None


def main() -> int:
    if len(sys.argv) < 2:
        print(__doc__)
        return 2

    path = sys.argv[1]
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)

    app = find_app_process()
    if app is None:
        print("warning: no uvicorn running config.asgi:application — process columns will be empty")
    else:
        app.cpu_percent(None)  # prime the interval-based reading

    connection = psycopg.connect(DSN, autocommit=True)
    previous_sessions = None
    started = time.monotonic()

    print(f"sampling to {path} — Ctrl-C to stop")
    with open(path, "w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(COLUMNS)

        try:
            while True:
                tick = time.monotonic()
                states = {"active": 0, "idle": 0, "idle in transaction": 0}
                max_idle = 0.0

                with connection.cursor() as cursor:
                    cursor.execute(STATE_QUERY, (DB_NAME,))
                    for state, count, oldest in cursor.fetchall():
                        states[state or "unknown"] = count
                        if state == "idle":
                            max_idle = float(oldest)

                    cursor.execute(SESSIONS_QUERY, (DB_NAME,))
                    row = cursor.fetchone()
                    sessions = int(row[0]) if row else 0

                delta = 0 if previous_sessions is None else sessions - previous_sessions
                previous_sessions = sessions

                threads = fds = rss = cpu = ""
                if app is not None and app.is_running():
                    with app.oneshot():
                        threads = app.num_threads()
                        fds = app.num_fds()
                        rss = round(app.memory_info().rss / 1024 / 1024, 1)
                    cpu = round(app.cpu_percent(None), 1)

                writer.writerow(
                    [
                        datetime.now(timezone.utc).isoformat(timespec="seconds"),
                        round(tick - started, 1),
                        states.get("active", 0),
                        states.get("idle", 0),
                        states.get("idle in transaction", 0),
                        sum(states.values()),
                        round(max_idle, 2),
                        sessions,
                        delta,
                        threads,
                        fds,
                        rss,
                        cpu,
                    ]
                )
                handle.flush()

                time.sleep(max(0.0, 1.0 - (time.monotonic() - tick)))
        except KeyboardInterrupt:
            print(f"\nstopped — {path}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
