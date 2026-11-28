# ROADMAP.md — SQLGlot Hardening & Evolution Roadmap

**Branch**: `ai-lab/sqlglot-hardening` (from `main` `ba06510`)
**Last Updated**: 2026-11-27

---

## Pillar 1: 25+ SQL Dialect Round-Trip & Differential Fuzzing (`tests/lab/`)
- [x] **F1.1**: Multi-dialect round-trip fuzzer across 27 SQLGlot dialects (`tests/lab/test_roundtrip_fuzzer.py`, committed `a6879e7`).
- [x] **F1.2**: Optimizer semantic differential oracle across `sqlite3`, `duckdb`, and `sqlglot.executor` (`tests/lab/test_optimizer_oracle.py`, committed `a6879e7`) + Hour-2 Nested CTE/Window/OUTER JOIN/3VL & 4-dialect cross-transpilation fuzzer (`tests/lab/test_hour2_focus_fuzzer.py`).
- [x] **F1.3 (Complete — Ready for Review/Commit)**: True **Delta-Debugging (`ddmin`) AST/SQL automatic minimizer** (`tests/lab/ddmin.py` + `tests/lab/test_ddmin.py`, 7/7 PASS, -74% chars/-70% nodes on live BUG-1) integrated with all 3 fuzzers/oracles.

## Pillar 2: SQL Optimizer Pass Deepening & Semantic Mine-Sweeping (`sqlglot/optimizer/`) — **TOP PRIORITY (1 Bug = 1 Upstream Commit with `Wrong SQL -> Correct SQL`)**
- [x] **EMERGENCY TOP PRIORITY — C-1 (`tokenizer_core.py` nested block comments silent `WHERE` deletion) — MERGED Commit #6 (`83a58e3`, 1,855/1,855 PASS, TOP of `UPSTREAM_CANDIDATES.md`)**
- [ ] **EMERGENCY TOP PRIORITY — C-2 (`parser.py` `CONNECT BY` global `ClassVar` process poisoning) — Commit #7 IN PROGRESS**
- [ ] **EMERGENCY TOP PRIORITY — C-1b (`tokenizer_core.py` operator comment-delimiter stealing: Postgres `#--` silent `OR 1=1` SQL injection, DuckDB `//*`, Postgres `||/*`/`|/*` — caught by Comment Invariance Fuzzer!) — Commit #8 NEXT**
- [x] **EMERGENCY TOP PRIORITY — Codebase-Wide Global Mutable State Audit (Slot 3 COMPLETE — 7 Real Bugs Found!)**:
  - **G-1 [P0 — CRITICAL — Commit #9 NEXT]**: `dialects/bigquery.py:120-132` mutates `TypeAnnotator.COERCES_TO` sets in place on import -> corrupts `COALESCE(VARCHAR, DATE)` in Postgres/DuckDB/Snowflake/Presto!
  - **G-3 [P0/P1]**: `typing/hive.py:98-99` stores raw global mutable `exp.DataType` singletons (`ARRAY<STRING>`, `MAP<STRING, STRING>`) mutated across Spark/Hive/Databricks queries!
  - **G-4 [P1]**: `generators/bigquery.py:394-407` `_json_extract_sql` clobbers `_quote_json_path_key_using_brackets` on nested `JSON_QUERY` -> invalid BigQuery JSONPath!
  - **G-5 [P1]**: `dialects/dialect.py:352-357` `_Dialect.__new__` `.pop()`s inherited `gen_cls.TRANSFORMS` in place!
  - **G-6 [P1]**: `schema.py:650-705` `MappingSchema` cache omits `quoted`, `_type_mapping_cache` ignores `dialect` & returns uncopied mutable `DataType`, `copy()` shallow-copies nested dicts!
- [x] **EMERGENCY TOP PRIORITY — Wide-Range Comment Invariance Fuzzer (`tests/lab/test_comment_invariance_fuzzer.py`, MERGED `83a58e3` — caught CVE-grade P0 `C-1b` on Day 1!)**
- [x] **O2.1 (P0 — Merged `c30de82`)**: `eliminate_joins.py` + `tests/lab/test_regressions_pr1.py`.
- [x] **O2.2 (P0 — Merged `b93bd35` & `a972068`)**: `optimize_joins.py` & `pushdown_predicates.py` + `tests/lab/test_regressions_pr2.py`.
- [ ] **O2.3 (P0 — Resume After C-1/C-2, 1 Bug Per Commit — Enriched with 31-Bug `ddmin` Campaign)**:
  - `merge_subqueries.py`: BUG-1/S8 (WIP paused cleanly — comma-join associativity + no-subquery-in-`ON` rework ready) & S12 (nested `exp.Window` / `USING SAMPLE`).
  - `parser.py` + `simplify.py`: **B-1/C-3** `NOT (val > ALL(arr))` & `NOT (val = SOME(arr))` 50% silent data loss in DuckDB & Postgres!
  - `unnest_subqueries.py`: **B-2** (`IN` + `HAVING`/`QUALIFY`/`WINDOW`/`DISTINCT ON` 100% data loss/crash), **B-3** (correlated scalar `GROUP BY` row duplication), S4 (tuple `IN`), S6 (`EXISTS`+`UNNEST`), S7a (`NOT EXISTS` NULL 3VL).
  - `eliminate_subqueries.py`: **B-6a–6d** (correlated `LATERAL`/`EXISTS` CTE hoisting, nested `WITH RECURSIVE` dropping `RECURSIVE`, double-wrapped `("cte" AS "cte")`, `TABLESAMPLE`/`RAND()`).
  - `pushdown_projections.py`: **B-8** pruning sole window function in `QUALIFY` subquery crashing DuckDB.
  - `simplify.py` + `canonicalize.py`: **B-4** SQLite `label + 1 = 1 -> label = 0` & **B-5** SQLite `label + '5' -> label || '5'`.
  - `scope.py` + `qualify_columns.py`: **B-9/BUG-13** self-shadowing `LATERAL`/`UNNEST` crash.
  - Category (C) Crashes: `jsonpath.py` EOF `IndexError`, `Filter+OVER` 5-dialect `AttributeError`, 18-dialect `JSONPathRecursive` `ValueError`, `_kv_to_prop_eq`, `build_var_map`, `() => 1`, pipe `|>`, Doris `STRING_AGG` separator duplication, ClickHouse `VALUES ()`.
  - Category (A) Dialect P0/P1: DuckDB `ARRAY_AGG IGNORE NULLS ORDER BY LIMIT`, `tsql -> duckdb` `APPLY` missing `ON TRUE`, `mysql/clickhouse -> duckdb/postgres` `WITH ROLLUP`/`WITH CUBE`, `trino -> duckdb` `REDUCE` 4th lambda, `mysql -> 5 dialects` `XOR`, `snowflake -> sqlite` `EQUAL_NULL`.

## Pillar 3: Lexer / Parser / Generator Hot-Path Performance (**DEFERRED until P0 Semantic Bugs Complete**, per Checkpoint 3)
- [ ] **P3.1**: Build reproducible large-SQL (10k+ lines) benchmark & profiler suite in `benchmarks/lab/` measuring parse, transpile, optimize wall time, peak memory (`tracemalloc`), and SHA-256 byte-for-byte output equivalence.
- [ ] **P3.2**: Profile `tokenizer_core.py`, `parser.py`, `expressions/core.py`, and `generator.py` with `cProfile` on `benchmarks/parse.py` + `benchmarks/lab/` workloads (`large_in`, `values`, `many_numbers`, `many_unions`, `large_case`, `complex_where`, 10k-line ETL script).
- [ ] **P3.3**: Land targeted pure-Python, mypyc-compatible algorithmic/caching/allocation optimizations delivering **>= 15% measured speedup** with 0 regressions and byte-identical SQL/AST output.

## Pillar 4: Strict Static Typing & Modern Dialect Edge Coverage
- [ ] **T4.1**: Tighten `mypy` coverage on core `sqlglot/` modules (annotate untyped hot functions like `unnest()`, `decorrelate()`, `propagate_constants()`, keep `sqlglotc` mypyc build 100% compatible, no `# type: ignore`).
- [ ] **D4.2 (P0/P1 — Verified by Audit)**: Fix modern SQL edge bugs across DuckDB, ClickHouse, Postgres, and MySQL (zero conflict with native tests):
  - **DuckDB**: `_parse_lambda()` returning `None` instead of `super()._parse_lambda()` on backtrack (`LIST_FILTER(arr, lambda -> lambda > 0)`, `f(lambda(x))`); `objectinsert_sql()` raw f-string unquoted keys (`"a b" := 1`).
  - **ClickHouse**: `INNER ASOF/ANY JOIN` swapping `side`/`kind` & `LEFT OUTER ANY JOIN` `ParseError`; `ARRAY JOIN` scope-blind `find_all(exp.Table)` corrupting subqueries; dead mixed-case `"L2Distance"` key in `FUNCTIONS`; `APPLY(lambda)` / `COLUMNS(a, b)` / `COLUMNS(...) APPLY(...) AS alias`.
  - **Postgres**: `ARRAY_CONTAINS(NULL, val)` returning `FALSE` instead of `NULL`; duplicate `exp.UnixToTime` dict key & destructive `param_constraint.pop()` under `copy=False`.
  - **MySQL**: `TimestampTrunc(..., WEEK)` anchoring on Saturday `0000-01-01` instead of Monday.
  - *(Flagged for human checkpoint in `HOURLY_BRIEF.md`: S3 `arrayany_sql` empty-array `TRUE` bug & ClickHouse `<> ANY` -> `NOT has` bug have existing native tests explicitly asserting the buggy SQL — will not alter native test assertions without explicit human approval.)*

---

## PR / Commit Pipeline (Tracked Live)
*(PRs are sliced narrowly, verified with full tests + ruff + mypy, and must receive `VERDICT: APPROVE` from `reviewer-agent` before commit.)*
