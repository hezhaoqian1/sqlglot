from __future__ import annotations

import argparse
import cProfile
import dataclasses
import hashlib
import io
import json
import platform
import pstats
import statistics
import sys
import time
import tracemalloc
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

import sqlglot
import sqlglot.expressions.core as expr_core
from sqlglot.optimizer import optimize


def build_analytical_10k_sql(num_ctes: int = 125) -> str:
    """Build a realistic 10,000+ line multi-CTE analytical SQL script."""
    cte_blocks: list[str] = []
    for i in range(num_ctes):
        src = "raw_orders" if i == 0 else f"stage_{i - 1}"
        dim = f"dim_segment_{i % 5}"
        lines: list[str] = [
            f"  -- Stage {i}: cohort enrichment and window metrics",
            f"  stage_{i} AS (",
            "    SELECT",
            "      s.order_id,",
            "      s.customer_id,",
            "      s.region_id,",
            "      s.event_date,",
            f"      COALESCE(s.net_amount, 0.0) + {i % 7}.50 AS net_amount,",
            f"      CAST(s.quantity AS BIGINT) * {(i % 4) + 1} AS quantity,",
            "      CASE",
            f"        WHEN s.net_amount > {(i + 1) * 100} AND d.tier = 'enterprise' THEN 'platinum'",
            f"        WHEN s.net_amount > {(i + 1) * 50} OR d.tier = 'growth' THEN 'gold'",
            f"        WHEN s.net_amount BETWEEN {i} AND {i + 50} THEN 'silver'",
            "        WHEN s.net_amount IS NULL THEN 'unknown'",
            "        ELSE 'standard'",
            "      END AS value_bucket,",
            "      ROW_NUMBER() OVER (",
            "        PARTITION BY s.region_id, d.tier",
            "        ORDER BY s.net_amount DESC NULLS LAST, s.order_id ASC",
            "      ) AS region_rank,",
            "      SUM(s.net_amount) OVER (",
            "        PARTITION BY s.customer_id",
            "        ORDER BY s.event_date ASC",
            "        ROWS BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW",
            "      ) AS running_spend,",
            "      AVG(s.net_amount) OVER (",
            "        PARTITION BY s.region_id",
            "        ORDER BY s.event_date ASC",
            "        ROWS BETWEEN 3 PRECEDING AND CURRENT ROW",
            "      ) AS rolling_avg_spend,",
            f"      NULLIF(s.discount_pct, 0) AS effective_discount_{i % 3},",
        ]
        for k in range(10):
            lines.append(
                f"      COALESCE(s.metric_{k}, {(i + k) % 19}) + "
                f"CASE WHEN d.is_active = 1 THEN {k + 1} ELSE 0 END AS metric_{k},"
            )
        lines.extend(
            [
                "      s.discount_pct,",
                "      d.tier AS segment_tier",
                f"    FROM {src} AS s",
                f"    LEFT JOIN {dim} AS d",
                "      ON s.customer_id = d.customer_id",
                "      AND d.is_active = 1",
                "    INNER JOIN dim_calendar AS cal",
                "      ON s.event_date = cal.cal_date",
                "    WHERE",
                f"      s.order_id > {i}",
                "      AND (",
                f"        s.net_amount >= -{i % 10}",
                "        OR s.net_amount IS NULL",
                "      )",
                "      AND cal.fiscal_year IN (2023, 2024, 2025, 2026)",
                "      AND s.region_id NOT IN (998, 999)",
                "      AND EXISTS (",
                "        SELECT 1",
                "        FROM active_accounts AS aa",
                "        WHERE aa.customer_id = s.customer_id",
                "          AND aa.status <> 'closed'",
                "      )",
                "    GROUP BY",
                "      s.order_id,",
                "      s.customer_id,",
                "      s.region_id,",
                "      s.event_date,",
                "      s.net_amount,",
                "      s.quantity,",
                "      s.discount_pct,",
                "      d.tier,",
                "      d.is_active,",
                "      s.metric_0,",
                "      s.metric_1,",
                "      s.metric_2,",
                "      s.metric_3,",
                "      s.metric_4,",
                "      s.metric_5,",
                "      s.metric_6,",
                "      s.metric_7,",
                "      s.metric_8,",
                "      s.metric_9",
                "    HAVING",
                "      COUNT(*) >= 1",
                "  )",
            ]
        )
        cte_blocks.append("\n".join(lines))

    final_stage = f"stage_{num_ctes - 1}"
    tail = "\n".join(
        [
            "SELECT",
            "  f.region_id,",
            "  f.value_bucket,",
            "  f.segment_tier,",
            "  COUNT(*) AS order_cnt,",
            "  COUNT(DISTINCT f.customer_id) AS unique_customers,",
            "  SUM(f.net_amount) AS total_net_amount,",
            "  AVG(f.rolling_avg_spend) AS mean_rolling_spend,",
            "  MAX(f.running_spend) AS peak_running_spend",
            f"FROM {final_stage} AS f",
            "WHERE",
            "  f.region_rank <= 100",
            "  AND f.value_bucket <> 'unknown'",
            "GROUP BY",
            "  f.region_id,",
            "  f.value_bucket,",
            "  f.segment_tier",
            "ORDER BY",
            "  total_net_amount DESC NULLS LAST,",
            "  f.region_id ASC",
            "LIMIT 500",
        ]
    )
    return "WITH\n" + ",\n".join(cte_blocks) + "\n" + tail


def build_massive_in_list_sql(n_items: int = 25000) -> str:
    str_vals = ", ".join(f"'user_{i:06d}'" for i in range(n_items))
    int_vals = ", ".join(str(i) for i in range(n_items))
    return (
        f"SELECT order_id, user_id, amount FROM fact_orders "
        f"WHERE user_id IN ({str_vals}) OR order_id IN ({int_vals})"
    )


def build_massive_values_sql(n_rows: int = 2500, n_cols: int = 16) -> str:
    rows: list[str] = []
    for i in range(n_rows):
        vals = ", ".join(f"'v_{i}_{j}'" if j % 2 else str(i * n_cols + j) for j in range(n_cols))
        rows.append(f"({vals})")
    return "INSERT INTO staging_events VALUES\n" + ",\n".join(rows)


def build_massive_union_all_sql(n_branches: int = 600) -> str:
    branches = [
        f"SELECT {i} AS src_id, id, grp, COALESCE(amt, {i}) AS amt, 'src_{i}' AS tag "
        f"FROM shard_{i % 32} WHERE grp = {i % 16} AND amt >= 0"
        for i in range(n_branches)
    ]
    return "\nUNION ALL\n".join(branches)


def build_massive_case_when_sql(n_branches: int = 2000) -> str:
    whens = "\n".join(
        f"    WHEN code = {i} AND status = 'ok' THEN 'bucket_{i % 50}'" for i in range(n_branches)
    )
    return f"SELECT id,\n  CASE\n{whens}\n    ELSE 'other'\n  END AS bucket\nFROM fact_orders"


def build_massive_projection_sql(n_cols: int = 2500) -> str:
    exprs = [
        f"  COALESCE(CAST(c_{i} AS DOUBLE PRECISION), {i % 17}.0) * {(i % 5) + 1} AS out_{i}"
        for i in range(n_cols)
    ]
    return "SELECT\n" + ",\n".join(exprs) + "\nFROM wide_feature_table WHERE is_active = 1"


OPTIMIZE_SCHEMA: dict[str, object] = {
    "orders": {
        "order_id": "INT",
        "customer_id": "INT",
        "region_id": "INT",
        "product_id": "INT",
        "amount": "DOUBLE",
        "discount": "DOUBLE",
        "status": "VARCHAR",
        "created_at": "DATE",
        "extra_1": "VARCHAR",
        "extra_2": "VARCHAR",
        "extra_3": "INT",
    },
    "customers": {
        "customer_id": "INT",
        "region_id": "INT",
        "tier": "VARCHAR",
        "country": "VARCHAR",
        "is_active": "INT",
        "signup_date": "DATE",
        "unused_note": "VARCHAR",
    },
    "products": {
        "product_id": "INT",
        "category": "VARCHAR",
        "unit_cost": "DOUBLE",
        "supplier_id": "INT",
        "unused_sku": "VARCHAR",
    },
    "regions": {
        "region_id": "INT",
        "region_name": "VARCHAR",
        "timezone": "VARCHAR",
    },
    "returns": {
        "return_id": "INT",
        "order_id": "INT",
        "refund_amt": "DOUBLE",
        "reason": "VARCHAR",
    },
    "suppliers": {
        "supplier_id": "INT",
        "supplier_name": "VARCHAR",
        "country": "VARCHAR",
    },
}


def build_large_optimize_sql(n_ctes: int = 16) -> str:
    """Build a complex multi-CTE, multi-join, predicate-heavy optimizable SQL query."""
    ctes: list[str] = [
        """base_orders AS (
  SELECT
    o.order_id,
    o.customer_id,
    o.region_id,
    o.product_id,
    o.amount,
    o.discount,
    o.status,
    o.extra_1,
    o.extra_2,
    o.extra_3,
    c.tier,
    c.country,
    c.is_active,
    c.unused_note,
    p.category,
    p.unit_cost,
    p.supplier_id,
    p.unused_sku
  FROM orders AS o
  INNER JOIN customers AS c ON o.customer_id = c.customer_id
  INNER JOIN products AS p ON o.product_id = p.product_id
  LEFT JOIN regions AS r ON o.region_id = r.region_id
  WHERE (o.amount > 0 OR o.amount = 0)
    AND (c.is_active = 1 AND NOT (c.tier = 'banned'))
    AND (p.unit_cost >= 0 OR p.category IS NOT NULL)
)"""
    ]
    for i in range(1, n_ctes):
        prev = "base_orders" if i == 1 else f"step_{i - 1}"
        ctes.append(
            f"""step_{i} AS (
  SELECT
    b.order_id,
    b.customer_id,
    b.region_id,
    b.product_id,
    b.amount + {i} AS amount,
    b.discount,
    b.status,
    b.tier,
    b.country,
    b.category,
    b.unit_cost,
    b.supplier_id,
    b.extra_1
  FROM {prev} AS b
  WHERE (b.amount >= -{i} OR b.status = 'completed')
    AND (b.region_id > 0 AND b.region_id < 1000)
)"""
        )
    last = f"step_{n_ctes - 1}"
    return (
        "WITH\n"
        + ",\n".join(ctes)
        + f""",
unused_cte AS (
  SELECT supplier_id, supplier_name FROM suppliers WHERE country = 'US'
),
agg_by_region AS (
  SELECT
    s.region_id,
    s.category,
    COUNT(*) AS order_cnt,
    SUM(s.amount - COALESCE(s.discount, 0.0)) AS net_rev,
    AVG(s.unit_cost) AS avg_cost
  FROM {last} AS s
  INNER JOIN suppliers AS sup ON s.supplier_id = sup.supplier_id
  WHERE EXISTS (
    SELECT 1 FROM returns AS ret
    WHERE ret.order_id = s.order_id AND ret.refund_amt >= 0
  )
    AND (s.tier IN ('enterprise', 'growth', 'starter') OR s.country = 'US')
    AND NOT (s.status = 'cancelled' OR s.status = 'fraud')
  GROUP BY s.region_id, s.category
  HAVING COUNT(*) >= 1
)
SELECT
  a.region_id,
  r.region_name,
  a.category,
  a.order_cnt,
  a.net_rev,
  a.avg_cost
FROM agg_by_region AS a
LEFT JOIN regions AS r ON a.region_id = r.region_id
WHERE a.net_rev > 100 AND (r.region_name IS NOT NULL OR a.order_cnt > 5)
ORDER BY a.net_rev DESC, a.region_id ASC
LIMIT 100"""
    )


@dataclasses.dataclass(frozen=True)
class Workload:
    name: str
    sql: str
    ops: tuple[str, ...]
    schema: dict[str, object] | None = None


@dataclasses.dataclass
class BenchResult:
    key: str
    workload: str
    op: str
    lines: int
    bytes_len: int
    runs: int
    median_ms: float
    best_ms: float
    peak_mb: float
    sha256: str


def build_workloads(only: set[str] | None = None) -> list[Workload]:
    specs: tuple[tuple[str, Callable[[], str], tuple[str, ...], dict[str, object] | None], ...] = (
        ("analytical_10k", lambda: build_analytical_10k_sql(125), ("parse", "transpile"), None),
        ("massive_in_list", lambda: build_massive_in_list_sql(25000), ("parse", "transpile"), None),
        (
            "massive_values",
            lambda: build_massive_values_sql(2500, 16),
            ("parse", "transpile"),
            None,
        ),
        (
            "massive_union_all",
            lambda: build_massive_union_all_sql(600),
            ("parse", "transpile"),
            None,
        ),
        (
            "massive_case_when",
            lambda: build_massive_case_when_sql(2000),
            ("parse", "transpile"),
            None,
        ),
        (
            "massive_projection",
            lambda: build_massive_projection_sql(2500),
            ("parse", "transpile"),
            None,
        ),
        (
            "large_optimize",
            lambda: build_large_optimize_sql(16),
            ("parse", "transpile", "optimize"),
            OPTIMIZE_SCHEMA,
        ),
    )
    return [
        Workload(name, builder(), ops, schema=schema)
        for name, builder, ops, schema in specs
        if only is None or name in only
    ]


def _sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _make_op_fn(workload: Workload, op: str) -> tuple[Callable[[], Any], Callable[[Any], str]]:
    sql = workload.sql
    if op == "parse":
        return (
            lambda: sqlglot.parse_one(sql, read="postgres"),
            lambda ast: ast.sql(dialect="postgres"),
        )
    if op == "transpile":
        return (
            lambda: sqlglot.transpile(sql, read="postgres", write="duckdb")[0],
            lambda out: str(out),
        )
    if op == "optimize":
        schema = workload.schema or {}
        return (
            lambda: optimize(sql, schema=schema, dialect="postgres").sql(dialect="postgres"),
            lambda out: str(out),
        )
    raise ValueError(f"Unsupported op: {op}")


def run_single_benchmark(workload: Workload, op: str, runs: int) -> BenchResult:
    fn, to_sql = _make_op_fn(workload, op)

    # Warmup + deterministic output hash
    warmup_out = fn()
    output_hash = _sha256_text(to_sql(warmup_out))
    del warmup_out

    # Timed wall-clock runs (without tracemalloc overhead)
    timings_ms: list[float] = []
    for _ in range(runs):
        t0 = time.perf_counter()
        _ = fn()
        timings_ms.append((time.perf_counter() - t0) * 1000.0)

    # Dedicated peak memory measurement
    tracemalloc.start()
    try:
        _ = fn()
        _, peak_bytes = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()

    return BenchResult(
        key=f"{workload.name}:{op}",
        workload=workload.name,
        op=op,
        lines=workload.sql.count("\n") + 1,
        bytes_len=len(workload.sql.encode("utf-8")),
        runs=runs,
        median_ms=round(statistics.median(timings_ms), 3),
        best_ms=round(min(timings_ms), 3),
        peak_mb=round(peak_bytes / (1024.0 * 1024.0), 3),
        sha256=output_hash,
    )


def run_profile_suite(workloads: Sequence[Workload], top_n: int = 25) -> None:
    phases: dict[str, list[Callable[[], Any]]] = {"parse": [], "transpile": [], "optimize": []}
    for wl in workloads:
        for op in wl.ops:
            fn, _ = _make_op_fn(wl, op)
            phases[op].append(fn)

    for phase_name, fns in phases.items():
        if not fns:
            continue
        prof = cProfile.Profile()
        prof.enable()
        for fn in fns:
            fn()
        prof.disable()

        print(f"\n================ cProfile [{phase_name}] Top {top_n} by cumtime ================")
        s_cum = io.StringIO()
        pstats.Stats(prof, stream=s_cum).strip_dirs().sort_stats("cumtime").print_stats(top_n)
        print(s_cum.getvalue().rstrip())

        print(f"\n================ cProfile [{phase_name}] Top {top_n} by tottime ================")
        s_tot = io.StringIO()
        pstats.Stats(prof, stream=s_tot).strip_dirs().sort_stats("tottime").print_stats(top_n)
        print(s_tot.getvalue().rstrip())


def _runtime_mode() -> str:
    path = getattr(expr_core, "__file__", "") or ""
    return "pure-python" if path.endswith(".py") else "sqlglotc"


def _print_results_table(results: Sequence[BenchResult]) -> None:
    header = (
        f"{'Benchmark':<30} | {'Lines':>6} | {'KB':>7} | "
        f"{'Median ms':>10} | {'Best ms':>10} | {'Peak MB':>8} | {'SHA-256 (16)'}"
    )
    print(header)
    print("-" * len(header))
    for r in results:
        kb = r.bytes_len / 1024.0
        print(
            f"{r.key:<30} | {r.lines:>6} | {kb:>7.1f} | "
            f"{r.median_ms:>10.2f} | {r.best_ms:>10.2f} | {r.peak_mb:>8.2f} | {r.sha256[:16]}"
        )


def _compare_with_baseline(results: Sequence[BenchResult], baseline_path: Path) -> bool:
    baseline_data = json.loads(baseline_path.read_text(encoding="utf-8"))
    base_map: dict[str, dict[str, Any]] = {
        entry["key"]: entry for entry in baseline_data.get("results", [])
    }
    print(f"\n=== Comparison vs baseline: {baseline_path} ===")
    print(f"{'Benchmark':<30} | {'Base ms':>9} | {'Curr ms':>9} | {'Speedup':>8} | {'SHA-256'}")
    print("-" * 78)
    all_hashes_ok = True
    for r in results:
        base = base_map.get(r.key)
        if base is None:
            print(f"{r.key:<30} | {'N/A':>9} | {r.median_ms:>9.2f} | {'N/A':>8} | NEW")
            continue
        base_ms = float(base["median_ms"])
        speedup = base_ms / r.median_ms if r.median_ms > 0 else float("inf")
        hash_ok = base["sha256"] == r.sha256
        if not hash_ok:
            all_hashes_ok = False
        status = "MATCH" if hash_ok else "MISMATCH!"
        print(f"{r.key:<30} | {base_ms:>9.2f} | {r.median_ms:>9.2f} | {speedup:>7.2f}x | {status}")
    return all_hashes_ok


def _parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="SQLGlot reproducible large-SQL micro-benchmarks")
    parser.add_argument("--runs", type=int, default=5, help="Timed iterations per benchmark")
    parser.add_argument(
        "--only",
        type=str,
        default="",
        help="Comma-separated subset of workload names to run",
    )
    parser.add_argument(
        "--profile",
        action="store_true",
        help="Run cProfile and print top 25 cumtime/tottime functions per phase",
    )
    parser.add_argument("--json", type=str, default="", help="Write JSON results to path")
    parser.add_argument(
        "--compare",
        type=str,
        default="",
        help="Compare timings and SHA-256 hashes against a saved JSON baseline",
    )
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    # Deeply nested expressions (e.g. 600-way UNION ALL or large CASE) can use deep recursion
    sys.setrecursionlimit(max(sys.getrecursionlimit(), 15000))
    args = _parse_args(argv)
    wanted: set[str] | None = (
        {w.strip() for w in args.only.split(",") if w.strip()} if args.only else None
    )
    workloads = build_workloads(only=wanted)
    if args.only and not workloads:
        print(f"No matching workloads for --only={args.only!r}", file=sys.stderr)
        return 2

    mode = _runtime_mode()
    print(
        f"SQLGlot Large-SQL Benchmark Suite | python={platform.python_version()} | "
        f"mode={mode} | runs={args.runs}"
    )

    results: list[BenchResult] = []
    for wl in workloads:
        for op in wl.ops:
            results.append(run_single_benchmark(wl, op, runs=args.runs))

    print()
    _print_results_table(results)

    if args.json:
        payload = {
            "python_version": platform.python_version(),
            "platform": platform.platform(),
            "mode": mode,
            "runs": args.runs,
            "results": [dataclasses.asdict(r) for r in results],
        }
        out_path = Path(args.json)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
        print(f"\nSaved JSON baseline to {out_path}")

    hashes_ok = True
    if args.compare:
        hashes_ok = _compare_with_baseline(results, Path(args.compare))

    if args.profile:
        run_profile_suite(workloads, top_n=25)

    return 0 if hashes_ok else 1


if __name__ == "__main__":
    sys.exit(main())
