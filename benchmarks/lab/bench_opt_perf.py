from __future__ import annotations

import argparse
import dataclasses
import hashlib
import importlib
import inspect
import json
import math
import platform
import statistics
import sys
import time
import tracemalloc
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

import sqlglot
import sqlglot.expressions.core as expr_core
from sqlglot import Dialect, exp
from sqlglot.optimizer import RULES, optimize
from sqlglot.schema import ensure_schema

_REPO_ROOT = Path(__file__).resolve().parents[2]

ALL_PHASES: tuple[str, ...] = (
    "tokenize",
    "parse",
    "generate_copy",
    "generate_nocopy",
    "transpile",
    "optimize",
)


@dataclasses.dataclass(frozen=True)
class PerfWorkload:
    name: str
    suite: str  # "large" | "parse" | "tpch"
    queries: tuple[str, ...]
    read_dialect: str | None
    write_dialect: str | None
    opt_dialect: str | None = None
    schema: dict[str, object] | None = None


@dataclasses.dataclass
class PhaseResult:
    key: str
    workload: str
    suite: str
    phase: str
    queries: int
    lines: int
    bytes_len: int
    runs: int
    median_ms: float
    best_ms: float
    stdev_ms: float
    peak_mb: float | None
    sha256: str


@dataclasses.dataclass
class RuleBreakdownEntry:
    workload: str
    rule: str
    median_ms: float
    best_ms: float
    pct: float


def _ensure_repo_root_on_path() -> None:
    root_str = str(_REPO_ROOT)
    if root_str not in sys.path:
        sys.path.insert(0, root_str)


def _load_tpch_setup() -> tuple[tuple[str, ...], dict[str, object]]:
    _ensure_repo_root_on_path()
    from tests.helpers import TPCH_SCHEMA, load_sql_fixture_pairs

    queries = tuple(sql for _, sql, _ in load_sql_fixture_pairs("optimizer/tpc-h/tpc-h.sql"))
    schema: dict[str, object] = {k: dict(v) for k, v in TPCH_SCHEMA.items()}
    return queries, schema


def _load_parse_bench_queries() -> dict[str, str]:
    _ensure_repo_root_on_path()
    mod = importlib.import_module("benchmarks.parse")
    queries: dict[str, str] = dict(getattr(mod, "QUERIES"))
    return queries


def build_catalog(
    suite: str = "all",
    only: set[str] | None = None,
) -> list[PerfWorkload]:
    """Build unified pure-Python benchmark catalog across large SQL, parse.py, and TPC-H."""
    _ensure_repo_root_on_path()
    workloads: list[PerfWorkload] = []

    if suite in {"all", "large"}:
        from benchmarks.lab.bench_large_sql import (
            OPTIMIZE_SCHEMA,
            build_analytical_10k_sql,
            build_large_optimize_sql,
            build_massive_case_when_sql,
            build_massive_in_list_sql,
            build_massive_projection_sql,
            build_massive_union_all_sql,
            build_massive_values_sql,
        )

        large_specs: tuple[
            tuple[str, Callable[[], str], str | None, dict[str, object] | None], ...
        ] = (
            ("analytical_10k", lambda: build_analytical_10k_sql(125), None, None),
            ("massive_in_list", lambda: build_massive_in_list_sql(25000), None, None),
            ("massive_values", lambda: build_massive_values_sql(2500, 16), None, None),
            ("massive_union_all", lambda: build_massive_union_all_sql(600), None, None),
            ("massive_case_when", lambda: build_massive_case_when_sql(2000), None, None),
            ("massive_projection", lambda: build_massive_projection_sql(2500), None, None),
            ("large_optimize", lambda: build_large_optimize_sql(16), "postgres", OPTIMIZE_SCHEMA),
        )
        for name, builder, opt_dialect, schema in large_specs:
            if only is not None and name not in only:
                continue
            workloads.append(
                PerfWorkload(
                    name=name,
                    suite="large",
                    queries=(builder(),),
                    read_dialect="postgres",
                    write_dialect="duckdb",
                    opt_dialect=opt_dialect,
                    schema=schema,
                )
            )

    if suite in {"all", "parse"}:
        for name, sql in _load_parse_bench_queries().items():
            if only is not None and name not in only:
                continue
            workloads.append(
                PerfWorkload(
                    name=name,
                    suite="parse",
                    queries=(sql,),
                    read_dialect=None,
                    write_dialect=None,
                )
            )

    if suite in {"all", "tpch"} and (only is None or "tpch_opt_22" in only):
        tpch_queries, tpch_schema = _load_tpch_setup()
        workloads.append(
            PerfWorkload(
                name="tpch_opt_22",
                suite="tpch",
                queries=tpch_queries,
                read_dialect=None,
                write_dialect=None,
                opt_dialect=None,
                schema=tpch_schema,
            )
        )

    return workloads


def _sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _runtime_mode() -> str:
    path = getattr(expr_core, "__file__", "") or ""
    return "pure-python" if path.endswith(".py") else "sqlglotc"


def _benchmark_phase(
    workload: PerfWorkload,
    phase: str,
    runs: int,
    measure_memory: bool,
    parsed_cache: list[exp.Expr] | None = None,
) -> tuple[PhaseResult, list[exp.Expr] | None]:
    queries = workload.queries
    read_d = workload.read_dialect
    write_d = workload.write_dialect
    opt_d = workload.opt_dialect
    total_lines = sum(q.count("\n") + 1 for q in queries)
    total_bytes = sum(len(q.encode("utf-8")) for q in queries)

    if phase == "tokenize":
        dialect_obj = Dialect.get_or_raise(read_d)

        def _tok_run() -> list[list[Any]]:
            return [dialect_obj.tokenize(q) for q in queries]

        warm = _tok_run()
        digest = _sha256_text(
            "\n".join(f"{tok.token_type.name}:{tok.text}" for toks in warm for tok in toks)
        )
        del warm

        timings: list[float] = []
        for _ in range(runs):
            t0 = time.perf_counter()
            _ = _tok_run()
            timings.append((time.perf_counter() - t0) * 1000.0)

        peak_mb = _measure_peak_mb(_tok_run) if measure_memory else None
        return (
            _make_phase_result(
                workload, phase, total_lines, total_bytes, runs, timings, peak_mb, digest
            ),
            parsed_cache,
        )

    if phase == "parse":

        def _parse_run() -> list[exp.Expr]:
            return [sqlglot.parse_one(q, read=read_d) for q in queries]

        warm_asts = _parse_run()
        digest = _sha256_text("\n;\n".join(ast.sql(dialect=read_d) for ast in warm_asts))
        parsed_cache = warm_asts

        timings = []
        for _ in range(runs):
            t0 = time.perf_counter()
            _ = _parse_run()
            timings.append((time.perf_counter() - t0) * 1000.0)

        peak_mb = _measure_peak_mb(_parse_run) if measure_memory else None
        return (
            _make_phase_result(
                workload, phase, total_lines, total_bytes, runs, timings, peak_mb, digest
            ),
            parsed_cache,
        )

    if phase == "generate_copy":
        if parsed_cache is None:
            parsed_cache = [sqlglot.parse_one(q, read=read_d) for q in queries]
        base_asts = parsed_cache

        def _gen_copy_run() -> list[str]:
            return [ast.sql(dialect=write_d, copy=True) for ast in base_asts]

        warm_sqls = _gen_copy_run()
        digest = _sha256_text("\n;\n".join(warm_sqls))
        del warm_sqls

        timings = []
        for _ in range(runs):
            t0 = time.perf_counter()
            _ = _gen_copy_run()
            timings.append((time.perf_counter() - t0) * 1000.0)

        peak_mb = _measure_peak_mb(_gen_copy_run) if measure_memory else None
        return (
            _make_phase_result(
                workload, phase, total_lines, total_bytes, runs, timings, peak_mb, digest
            ),
            parsed_cache,
        )

    if phase == "generate_nocopy":
        if parsed_cache is None:
            parsed_cache = [sqlglot.parse_one(q, read=read_d) for q in queries]
        base_asts = parsed_cache

        # Pre-clone pristine AST copies outside the timed loop so copy=False mutations never leak
        warm_asts = [ast.copy() for ast in base_asts]
        warm_sqls = [ast.sql(dialect=write_d, copy=False) for ast in warm_asts]
        digest = _sha256_text("\n;\n".join(warm_sqls))
        del warm_asts, warm_sqls

        run_batches = [[ast.copy() for ast in base_asts] for _ in range(runs)]
        timings = []
        for batch in run_batches:
            t0 = time.perf_counter()
            _ = [ast.sql(dialect=write_d, copy=False) for ast in batch]
            timings.append((time.perf_counter() - t0) * 1000.0)
        del run_batches

        peak_mb = None
        if measure_memory:
            mem_batch = [ast.copy() for ast in base_asts]
            peak_mb = _measure_peak_mb(
                lambda: [ast.sql(dialect=write_d, copy=False) for ast in mem_batch]
            )
            del mem_batch

        return (
            _make_phase_result(
                workload, phase, total_lines, total_bytes, runs, timings, peak_mb, digest
            ),
            parsed_cache,
        )

    if phase == "transpile":

        def _transpile_run() -> list[str]:
            return [sqlglot.transpile(q, read=read_d, write=write_d)[0] for q in queries]

        warm_sqls = _transpile_run()
        digest = _sha256_text("\n;\n".join(warm_sqls))
        del warm_sqls

        timings = []
        for _ in range(runs):
            t0 = time.perf_counter()
            _ = _transpile_run()
            timings.append((time.perf_counter() - t0) * 1000.0)

        peak_mb = _measure_peak_mb(_transpile_run) if measure_memory else None
        return (
            _make_phase_result(
                workload, phase, total_lines, total_bytes, runs, timings, peak_mb, digest
            ),
            parsed_cache,
        )

    if phase == "optimize":
        schema = workload.schema or {}

        def _opt_run() -> list[str]:
            return [optimize(q, schema=schema, dialect=opt_d).sql(dialect=opt_d) for q in queries]

        warm_sqls = _opt_run()
        digest = _sha256_text("\n;\n".join(warm_sqls))
        del warm_sqls

        timings = []
        for _ in range(runs):
            t0 = time.perf_counter()
            _ = _opt_run()
            timings.append((time.perf_counter() - t0) * 1000.0)

        peak_mb = _measure_peak_mb(_opt_run) if measure_memory else None
        return (
            _make_phase_result(
                workload, phase, total_lines, total_bytes, runs, timings, peak_mb, digest
            ),
            parsed_cache,
        )

    raise ValueError(f"Unsupported phase: {phase!r}")


def _measure_peak_mb(fn: Callable[[], Any]) -> float:
    tracemalloc.start()
    try:
        _ = fn()
        _, peak_bytes = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()
    return round(peak_bytes / (1024.0 * 1024.0), 3)


def _make_phase_result(
    workload: PerfWorkload,
    phase: str,
    lines: int,
    bytes_len: int,
    runs: int,
    timings_ms: Sequence[float],
    peak_mb: float | None,
    sha256: str,
) -> PhaseResult:
    stdev_ms = statistics.stdev(timings_ms) if len(timings_ms) > 1 else 0.0
    return PhaseResult(
        key=f"{workload.name}:{phase}",
        workload=workload.name,
        suite=workload.suite,
        phase=phase,
        queries=len(workload.queries),
        lines=lines,
        bytes_len=bytes_len,
        runs=runs,
        median_ms=round(statistics.median(timings_ms), 3),
        best_ms=round(min(timings_ms), 3),
        stdev_ms=round(stdev_ms, 3),
        peak_mb=peak_mb,
        sha256=sha256,
    )


def run_optimizer_rule_breakdown(
    workload: PerfWorkload,
    runs: int,
) -> list[RuleBreakdownEntry]:
    """Measure per-rule wall-clock breakdown across all RULES for an optimizable workload."""
    schema_obj = ensure_schema(workload.schema or {}, dialect=workload.opt_dialect)
    possible_kwargs: dict[str, Any] = {
        "db": None,
        "catalog": None,
        "schema": schema_obj,
        "dialect": workload.opt_dialect,
        "sql": None,
        "isolate_tables": True,
        "quote_identifiers": False,
    }
    rule_specs: list[tuple[str, Any, dict[str, Any]]] = []
    for rule in RULES:
        name = getattr(rule, "__name__", repr(rule))
        params = inspect.getfullargspec(rule).args
        kwargs = {p: possible_kwargs[p] for p in params if p in possible_kwargs}
        rule_specs.append((name, rule, kwargs))

    per_rule_samples: dict[str, list[float]] = {name: [] for name, _, _ in rule_specs}

    for run_idx in range(runs + 1):  # +1 warmup iteration
        asts = [sqlglot.parse_one(q, read=workload.opt_dialect) for q in workload.queries]
        for name, rule, kwargs in rule_specs:
            t0 = time.perf_counter()
            asts = [rule(ast, **kwargs) for ast in asts]
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            if run_idx > 0:
                per_rule_samples[name].append(elapsed_ms)

    medians = {name: statistics.median(vals) for name, vals in per_rule_samples.items()}
    total_med = sum(medians.values()) or 1e-9

    return [
        RuleBreakdownEntry(
            workload=workload.name,
            rule=name,
            median_ms=round(medians[name], 3),
            best_ms=round(min(per_rule_samples[name]), 3),
            pct=round((medians[name] / total_med) * 100.0, 2),
        )
        for name, _, _ in rule_specs
    ]


def _verify_generate_copy_identity(results: Sequence[PhaseResult]) -> list[str]:
    """Verify generate_copy and generate_nocopy produce byte-for-byte identical SQL."""
    by_wl: dict[str, dict[str, PhaseResult]] = {}
    for r in results:
        by_wl.setdefault(r.workload, {})[r.phase] = r

    mismatches: list[str] = []
    for wl, phases in by_wl.items():
        c = phases.get("generate_copy")
        nc = phases.get("generate_nocopy")
        if c is not None and nc is not None and c.sha256 != nc.sha256:
            mismatches.append(
                f"{wl}: generate_copy ({c.sha256[:16]}) != generate_nocopy ({nc.sha256[:16]})"
            )
    return mismatches


def _print_results_table(results: Sequence[PhaseResult]) -> None:
    header = (
        f"{'Benchmark':<34} | {'Q':>2} | {'KB':>7} | "
        f"{'Median ms':>10} | {'Best ms':>10} | {'Stdev':>7} | {'Peak MB':>8} | {'SHA-256 (16)'}"
    )
    print(header)
    print("-" * len(header))
    for r in results:
        kb = r.bytes_len / 1024.0
        peak_str = f"{r.peak_mb:>8.2f}" if r.peak_mb is not None else f"{'N/A':>8}"
        print(
            f"{r.key:<34} | {r.queries:>2} | {kb:>7.1f} | "
            f"{r.median_ms:>10.2f} | {r.best_ms:>10.2f} | {r.stdev_ms:>7.2f} | "
            f"{peak_str} | {r.sha256[:16]}"
        )


def _print_breakdown_table(entries: Sequence[RuleBreakdownEntry]) -> None:
    if not entries:
        return
    print("\n=== Optimizer Per-Rule Breakdown ===")
    header = (
        f"{'Workload':<18} | {'Rule':<24} | {'Median ms':>10} | {'Best ms':>10} | {'Share %':>8}"
    )
    print(header)
    print("-" * len(header))
    for e in entries:
        print(
            f"{e.workload:<18} | {e.rule:<24} | "
            f"{e.median_ms:>10.2f} | {e.best_ms:>10.2f} | {e.pct:>7.2f}%"
        )


def _compare_with_baseline(results: Sequence[PhaseResult], baseline_path: Path) -> bool:
    baseline_data = json.loads(baseline_path.read_text(encoding="utf-8"))
    base_map: dict[str, dict[str, Any]] = {
        entry["key"]: entry for entry in baseline_data.get("results", [])
    }
    print(f"\n=== Comparison vs Baseline: {baseline_path} ===")
    print(
        f"{'Benchmark':<34} | {'Base ms':>9} | {'Curr ms':>9} | {'Best Spd':>8} | {'Med Spd':>8} | {'SHA-256'}"
    )
    print("-" * 92)

    all_hashes_ok = True
    phase_ratios: dict[str, list[float]] = {}

    for r in results:
        base = base_map.get(r.key)
        if base is None:
            print(f"{r.key:<34} | {'N/A':>9} | {r.median_ms:>9.2f} | {'N/A':>8} | {'N/A':>8} | NEW")
            continue
        base_med = float(base["median_ms"])
        base_best = float(base.get("best_ms", base_med))
        med_spd = base_med / r.median_ms if r.median_ms > 0 else float("inf")
        best_spd = base_best / r.best_ms if r.best_ms > 0 else float("inf")
        hash_ok = base["sha256"] == r.sha256
        if not hash_ok:
            all_hashes_ok = False
        if math.isfinite(med_spd) and med_spd > 0:
            phase_ratios.setdefault(r.phase, []).append(med_spd)
        status = "MATCH" if hash_ok else "MISMATCH!"
        print(
            f"{r.key:<34} | {base_med:>9.2f} | {r.median_ms:>9.2f} | "
            f"{best_spd:>7.2f}x | {med_spd:>7.2f}x | {status}"
        )

    if phase_ratios:
        print("\nGeometric-mean median speedup by phase:")
        for phase, ratios in phase_ratios.items():
            geomean = math.exp(sum(math.log(x) for x in ratios) / len(ratios))
            print(f"  {phase:<18}: {geomean:.3f}x ({len(ratios)} benchmarks)")

    return all_hashes_ok


def _parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="SQLGlot pure-Python performance & SHA-256 equivalence verifier"
    )
    parser.add_argument(
        "--suite",
        choices=("all", "large", "parse", "tpch"),
        default="all",
        help="Workload suite to run (default: all)",
    )
    parser.add_argument(
        "--only",
        type=str,
        default="",
        help="Comma-separated workload names to run",
    )
    parser.add_argument(
        "--phases",
        type=str,
        default=",".join(ALL_PHASES),
        help=f"Comma-separated phases from {','.join(ALL_PHASES)}",
    )
    parser.add_argument("--runs", type=int, default=5, help="Timed runs per benchmark (default: 5)")
    parser.add_argument(
        "--opt-breakdown",
        action="store_true",
        help="Print per-rule timing breakdown for optimizable workloads",
    )
    parser.add_argument(
        "--no-memory",
        action="store_true",
        help="Skip tracemalloc peak memory measurement",
    )
    parser.add_argument(
        "--require-pure-python",
        action="store_true",
        help="Fail if sqlglotc compiled extension is loaded instead of pure Python",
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
    sys.setrecursionlimit(max(sys.getrecursionlimit(), 15000))
    args = _parse_args(argv)

    mode = _runtime_mode()
    if args.require_pure_python and mode != "pure-python":
        print(f"ERROR: expected pure-python mode, got {mode}", file=sys.stderr)
        return 2

    if args.runs < 1:
        print("ERROR: --runs must be >= 1", file=sys.stderr)
        return 2

    requested_phases = tuple(p.strip() for p in args.phases.split(",") if p.strip())
    invalid_phases = [p for p in requested_phases if p not in ALL_PHASES]
    if invalid_phases:
        print(f"ERROR: unknown phases {invalid_phases}; valid: {ALL_PHASES}", file=sys.stderr)
        return 2

    only = {w.strip() for w in args.only.split(",") if w.strip()} if args.only else None
    workloads = build_catalog(suite=args.suite, only=only)
    if not workloads:
        print(
            f"ERROR: no workloads matched suite={args.suite!r}, only={args.only!r}",
            file=sys.stderr,
        )
        return 2

    print(
        f"SQLGlot Opt/Perf Verification Suite | python={platform.python_version()} | "
        f"mode={mode} | runs={args.runs} | workloads={len(workloads)} | "
        f"phases={','.join(requested_phases)}"
    )

    results: list[PhaseResult] = []
    breakdowns: list[RuleBreakdownEntry] = []

    for wl in workloads:
        parsed_cache: list[exp.Expr] | None = None
        for phase in requested_phases:
            if phase == "optimize" and wl.schema is None:
                continue
            res, parsed_cache = _benchmark_phase(
                workload=wl,
                phase=phase,
                runs=args.runs,
                measure_memory=not args.no_memory,
                parsed_cache=parsed_cache,
            )
            results.append(res)
        if args.opt_breakdown and wl.schema is not None:
            breakdowns.extend(run_optimizer_rule_breakdown(wl, runs=args.runs))

    print()
    _print_results_table(results)

    copy_mismatches = _verify_generate_copy_identity(results)
    if copy_mismatches:
        print("\nERROR: generate_copy vs generate_nocopy SHA-256 mismatch!", file=sys.stderr)
        for msg in copy_mismatches:
            print(f"  - {msg}", file=sys.stderr)

    if breakdowns:
        _print_breakdown_table(breakdowns)

    if args.json:
        payload = {
            "python_version": platform.python_version(),
            "platform": platform.platform(),
            "mode": mode,
            "runs": args.runs,
            "results": [dataclasses.asdict(r) for r in results],
            "opt_breakdown": [dataclasses.asdict(e) for e in breakdowns],
        }
        out_path = Path(args.json)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
        print(f"\nSaved JSON report to {out_path}")

    compare_ok = True
    if args.compare:
        compare_ok = _compare_with_baseline(results, Path(args.compare))

    return 0 if (compare_ok and not copy_mismatches) else 1


if __name__ == "__main__":
    sys.exit(main())
