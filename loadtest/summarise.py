"""Reduce one run's two CSVs to the handful of numbers the comparison turns on.

    .venv/bin/python -m loadtest.summarise loadtest/results/baseline

Reads `<prefix>.csv` (the sampler) and `<prefix>_stats.csv` (locust) and prints
a short block per run. Steady state is taken as the window where the load was
actually applied — samples with any connection open — so the idle numbers are
not diluted by the ramp and the drain.
"""

from __future__ import annotations

import csv
import sys


def _rows(path: str) -> list[dict]:
    with open(path, newline="") as handle:
        return list(csv.DictReader(handle))


def _number(value: str, default: float = 0.0) -> float:
    try:
        return float(value)
    except (TypeError, ValueError):
        return default


def summarise(prefix: str) -> None:
    samples = _rows(f"{prefix}.csv")
    loaded = [row for row in samples if _number(row["total"]) > 0]

    print(f"\n=== {prefix} ===")
    if not loaded:
        print("  no samples with an open connection — was the run happening?")
        return

    peak_total = max(_number(row["total"]) for row in loaded)
    peak_idle = max(_number(row["idle"]) for row in loaded)
    peak_active = max(_number(row["active"]) for row in loaded)
    mean_idle = sum(_number(row["idle"]) for row in loaded) / len(loaded)
    mean_active = sum(_number(row["active"]) for row in loaded) / len(loaded)
    max_idle_secs = max(_number(row["max_idle_secs"]) for row in loaded)
    # Churn is counted over every sample, not just the loaded ones. With the
    # release enabled a connection is open so briefly that many 1 Hz samples
    # catch none at all, so filtering to `loaded` would drop those samples'
    # deltas and under-report the very configuration that churns most.
    churn = sum(_number(row["sessions_delta"]) for row in samples)
    churn_window = max(1.0, _number(samples[-1]["elapsed"]) - _number(samples[0]["elapsed"]))
    peak_threads = max(_number(row["threads"]) for row in loaded)
    peak_fds = max(_number(row["fds"]) for row in loaded)
    peak_rss = max(_number(row["rss_mb"]) for row in loaded)

    print(f"  Postgres connections   peak {peak_total:.0f}  (idle {peak_idle:.0f}, active {peak_active:.0f})")
    print(f"  mean while loaded      idle {mean_idle:.1f}, active {mean_active:.1f}")
    print(f"  longest idle hold      {max_idle_secs:.2f}s")
    print(f"  connection churn       {churn:.0f} new sessions over {churn_window:.0f}s"
          f"  ({churn / churn_window:.1f}/s)")
    print(f"  samples with load      {len(loaded)} of {len(samples)}")
    print(f"  app process peak       {peak_threads:.0f} threads, {peak_fds:.0f} fds, {peak_rss:.0f} MB")

    # Drain: connections still open once the load stopped. A plateau that comes
    # back down is healthy; one that doesn't is a leak.
    tail = samples[len(samples) - 1] if samples else None
    if tail is not None:
        print(f"  after the run          {_number(tail['total']):.0f} connections still open")

    try:
        stats = _rows(f"{prefix}_stats.csv")
    except FileNotFoundError:
        return

    print("  locust:")
    for row in stats:
        name = row.get("Name", "")
        if name in ("conversation complete", "Aggregated") or name.startswith("POST turn[00]"):
            requests = row.get("Request Count", "0")
            failures = row.get("Failure Count", "0")
            median = row.get("Median Response Time", "")
            p95 = row.get("95%", "")
            print(f"    {name:<24} n={requests:<6} fail={failures:<5} p50={median}ms p95={p95}ms")


def main() -> int:
    if len(sys.argv) < 2:
        print(__doc__)
        return 2
    for prefix in sys.argv[1:]:
        summarise(prefix)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
