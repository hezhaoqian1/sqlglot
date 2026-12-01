# HELPER_BRIEF.md — SQLGlot Optimizer & Performance Team (`oss-sqlglot-2`)

**Last Updated**: 2026-12-02 03:32 +08:00
**Branch**: `ai-lab/sqlglot-optimizer` (branched from `ai-lab/sqlglot-hardening` @ `f77514d`)
**Workspace**: `D:\oss-labs\sqlglot-2` (`.venv` CPython 3.12.14, DuckDB 2.0.1, SQLite 3.53.1, ruff 0.15.6, mypy 2.4.1, pure Python)
**Board**: `D:\oss-labs\sqlglot-board\SYNC.md`

---

## 1. Baseline Verification (`f77514d`)

| Check | Command | Result | Details |
| :--- | :--- | :--- | :--- |
| Full `unittest` (pure Python) | `.venv/Scripts/python.exe -m unittest` | **PASS** | **2,370 / 2,370 OK** in `223.50s` |
| `ruff check` | `.venv/Scripts/ruff.exe check .` | **PASS** | `All checks passed!` |
| `ruff format --check` | `.venv/Scripts/ruff.exe format --check .` | **PASS** | `405 files already formatted` |
| `mypy` | `.venv/Scripts/mypy.exe sqlglot tests` | **PASS** | `Success: no issues found in 396 source files` |

---

## 2. Persistent Subagent Roster (`Model: inherit`, Reused Per `SUBAGENT_POLICY.md`)

| Role | Type | Conversation ID | Scope |
| :--- | :--- | :--- | :--- |
| Optimizer Core Engineer | `opt-compiler-agent` | `38758620-fc36-4f6c-a589-52e006e01a9a` | `sqlglot/optimizer/`, `sqlglot/executor/`, perf hot paths (`expressions/core.py`, `generator.py`, `parser.py`, `tokenizer_core.py`) |
| Fuzzer & Perf Bench Engineer | `opt-fuzz-bench-agent` | `cd9489af-cead-43e9-9a5f-c07220a51f18` | `tests/lab/test_opt_*.py`, `tests/lab/test_regressions_opt_*.py`, `benchmarks/lab/` |
| Optimizer Red-Team Auditor/Reviewer | `opt-reviewer-agent` | `e8a79f64-13aa-47fa-8e36-0c525856b752` | Read-only pre-commit `git diff` review (`APPROVE` / `REQUEST_CHANGES`) + deep optimizer/executor semantic audits |

---

## 3. Scope & Collaboration Guardrails

- **Our Domain**: Optimizer passes (`qualify`, `pushdown_predicates`, `pushdown_projections`, `simplify`, `annotate_types`, `canonicalize`, `merge_subqueries`, `unnest_subqueries`, `eliminate_subqueries`, `eliminate_joins`, `optimize_joins`, `scope`, `resolver`), execution layer (`sqlglot/executor/`), and parse/generate hot-path performance.
- **Main Agent (`oss-sqlglot`) Domain**: Cross-dialect transpilation (date/regex/string functions in `sqlglot/dialects/`, `sqlglot/parsers/`, `sqlglot/generators/`). Coordinate in `SYNC.md` before touching any shared file.
- **No-Conflict Hygiene**: Only edit `HELPER_BRIEF.md` (never `HOURLY_BRIEF.md` or `MEMORY.md`). Name all new lab tests `tests/lab/test_opt_*.py` or `tests/lab/test_regressions_opt_*.py`. Local commits only on `ai-lab/sqlglot-optimizer`.

---

## 4. Initial Pure-Python Hot-Path Profile (`f77514d`, CPython 3.12.14)

| Workload | KB | Tok ms | ParseOnly ms | ParseTot ms | Gen (`sql()`) ms | Gen % | Opt ms |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `analytical_10k` | 372.5 | 139.30 | 368.30 | 629.74 | 380.81 | 37.7% | — |
| `massive_in_list` | 526.3 | 607.72 | 625.33 | 1076.21 | 470.05 | 30.4% | — |
| `massive_values` | 369.2 | 472.81 | 572.25 | 930.30 | 242.73 | 20.7% | — |
| `massive_case_when` | 108.0 | 63.52 | 158.70 | 459.20 | 189.43 | 29.2% | — |
| `massive_projection` | 162.5 | 442.39 | 328.56 | 931.92 | 206.41 | 18.1% | — |
| `tpch` | 2.6 | 1.23 | 2.90 | 3.51 | 3.26 | 48.2% | — |
| `large_optimize` | 6.9 | 4.29 | 15.62 | 23.29 | 13.51 | 36.7% | 1948.92 |

**Top cProfile Hotspots Identified**:
- **Generate (`5.67s`)**: `core.py:__deepcopy__` + `core.py:__init__` + `append`/`set` = **`3.40s` (60.0% of all `sql()` time!)**; remaining `2.27s` in `generator.py:sql` / `expressions` / `literal_sql` / `binary` / `identifier_sql`.
- **Parse (`12.18s`)**: `tokenizer_core._scan` (`3.04s`), `parser._parse_types` (`1.00s` self for only 5,944 calls!), `core.__init__` (`0.84s` self / `1.11s` cum), `parser._advance` (`0.38s`), `core.update_positions` (`0.28s`), `core._set_parent` (`0.17s`).
- **Optimize (`large_optimize`, `1.95s`)**: `pushdown_predicates` takes `1,687.66 ms` (**86.6%**) due to repeated `simplify` / `uniq_sort` / `bfs` / `__deepcopy__` calls.

---

## 5. Ranked Optimizer / Executor / Perf Audit Backlog (Round 1 Complete)

Audited by `opt-reviewer-agent` (`e8a79f64`) against HEAD `f77514d` (all verified live-in-code; false positives and already-fixed `W4-2`/`W4-10`/`F2-F5` excluded):

### Tier 1 — Silent Wrong Results (Optimizer)
- **`T1-1` (`NEW-1` + SQLite cast a/c)**: `annotate_types._maybe_coerce` / `_annotate_div` / `BINARY_COERCIONS` + `canonicalize.remove_redundant_casts` & `simplify_conditionals` strip load-bearing `CAST`s (`DECIMAL(10,2)` truncation, `COALESCE(INT, VARCHAR)`, `VARCHAR(n)` width, SQLite `s + 1` / `IIF(i > 0, s, i)`) and flip `CASE WHEN TRUE THEN i ELSE s END` sort order.
- **`T1-2` (`W4-8`)**: `decimal_literal_type()` (`DuckDB`/`Postgres`) + `simplify._simplify_binary` exact-`Decimal` float folding corrupts `0.1 + 0.2 = 0.3`, `1e-1 + 2e-1 = 3e-1`, and `(1e0 + 1e0) / 3` int-division flip.
- **`T1-3` (`NEW-2`)**: `simplify_equality` IEEE-754 float absorption/precision (`x + 1e20 = 1e20 -> x = 0`, `x + 0.1 = 0.3 -> x = 0.2`).
- **`T1-4` (`NEW-3`)**: `pushdown_projections` silently prunes columns referenced via correlated whole-row `TableColumn`.
- **`T1-5` (`NEW-4`)**: `canonicalize.remove_redundant_casts` drops `exp.Date` timezone/modifiers & `TsOrDsToDate` format (+ `DATE()`/`TIMESTAMP()` crash).
- **`T1-6` (`NEW-5`)**: `unnest_subqueries` correlated `ALL` crashes DuckDB/Postgres/Executor (`ARRAY_ALL`) and returns phantom rows on Spark/BQ/Snowflake NULL-skipping `ARRAY_AGG`.

### Tier 2 — Runtime Crashes (Optimizer)
- **`OPT-QUAL-1`** *(DONE — Commit `c1de770`)*: shadowed outer alias qualification crash on correlated columns across `qualify_columns`, `unnest_subqueries`, `pushdown_predicates`, `optimize_joins`, `eliminate_joins`, and `merge_subqueries`.
- **`OPT-QUAL-2`**: `Resolver.get_source_columns` & `annotate_types` ignore `lateral_sources` (crashes `qualify()` & `optimize()` on `LATERAL` referencing preceding table/CTE column alias list).
- **`AUD3-6(a)/(d)`**: `Scope.columns` omits `cte_scopes` (must propagate to `scope.parent`, bypassing local `FROM`, to prevent misbinding!).
- **`AUD3-6(c)`**: `unnest_subqueries.decorrelate` lifts grandparent outer-table refs into `LEFT JOIN ON`.
- **`NEW-6`**: `merge_subqueries` merges derived table referenced as whole-row `TableColumn`.
- **`AUD3-6(b)`, `AUD3-7a/b`, `W4-11`**: `Window` alias expansion in `QUALIFY`/`GROUP BY`, named `WINDOW` alias expansion, multiple unaliased UDTFs, `ORDER BY (SELECT alias)`.

### Execution Layer (`sqlglot/executor/`, `sqlglot/planner.py`, `sqlglot/generators/python.py`)
- **`EXEC-1` (Tier 1 Wrong Result)**: Same-table `UNION [ALL]` / `INTERSECT` / `EXCEPT` dependency dict collision in `python.py:48-54` overwrites one branch!
- **`EXEC-2` (Tier 1 Wrong Result)**: `HAVING` without `GROUP BY` / SELECT aggregates silently dropped in `planner.py:171-186`.
- **`EXEC-3` (Tier 1 Wrong Result)**: `SEMI`/`ANTI` joins silently execute as `LEFT OUTER JOIN`.
- **`EXEC-4` (Tier 2 Crash)**: `GROUP BY` / `SELECT DISTINCT` crashes (`TypeError: None < None`) on >= 2 `NULL`s (`context.py:89-94`).
- **`EXEC-5` (Tier 1 Wrong Results + Crash)**: `env.py` `RIGHT(s, 0)`, `CONCAT_WS` NULL skipping, `ARRAYANY` 3VL / missing `ARRAYALL`, `BETWEEN` 3VL, `DATEDIFF` unit, `STRUCT` `None` keys.
- **`EXEC-6` (Tier 2 Crashes)**: `generators/python.py:43` simple `CASE` `SyntaxError` (`=`), `planner.py` group-key+agg `TypeError`, `ORDER BY` after `GROUP BY` `KeyError`, `DISTINCT` duplicate alias overwrite.

### Performance Track (`opt-reviewer-agent` auditing correctness traps now)
- **`PERF-1`**: `expressions/core.py` (`Expr.__deepcopy__` 60% of `sql()`, `Expr.__init__`, `_set_parent`, `update_positions`).
- **`PERF-2`**: `parser.py:7232` (`_parse_types` `1.00s` self-time for 5,944 calls) + `generator.py` (`sql()`, `expressions()`, `literal_sql()`, `binary()`).
- **`PERF-3`**: `pushdown_predicates` / `simplify` (`86.6%` of `large_optimize`).

---

## 6. Completed Commits on `ai-lab/sqlglot-optimizer`

| # | Commit | Scope | Summary & Live Verification |
| :---: | :--- | :--- | :--- |
| 1 | `c1de770` | `OPT-QUAL-1` (9 core files + 1 lab regression test) | Preserved shadowed outer correlated columns (`WHERE`, `HAVING`, `QUALIFY`, `ORDER BY`, `DISTINCT ON`, TVF/`LATERAL`, struct dot/star) across `qualify_columns`, `helpers`, `unnest_subqueries`, `pushdown_predicates`, `optimize_joins`, `eliminate_joins`, `merge_subqueries`, plus `CYCLIC_SELF_ALIAS_SHADOWS_OUTER` on `DuckDB`. Live verified on DuckDB 2.0.1 & SQLite 3.53.1; `opt-reviewer-agent` `APPROVE`; full `unittest` **2,380/2,380 OK**, `ruff` 0, `mypy` 0 (399 files). |
| 2 | *(this commit)* | `tests/lab/test_opt_diff_fuzzer.py`, `benchmarks/lab/bench_opt_perf.py`, `HELPER_BRIEF.md` | Added multi-type DuckDB 2.0.1 / SQLite 3.53.1 / `sqlglot.executor` optimizer differential fuzzer (15 query families, per-pass bisector, `ddmin`, 7/7 deterministic smoke tests in 0.46s; 7,500+ live fuzz checks executed uncovering 12+ DuckDB/SQLite silent wrong results & 8 executor bugs) + 6-phase pure-Python perf benchmark (`bench_opt_perf.py`, measuring `generate_copy` vs `generate_nocopy` 4.26x–4.63x `deepcopy` overhead with SHA-256 identity). Both `opt-reviewer-agent` `APPROVE`; full `unittest` **2,380/2,380 OK**, `ruff` 0, `mypy` 0. |

**Next Up**:
1. **`OPT-FLOAT-1`** (`simplify.py` + `canonicalize.py`, 0 dialect files): Fix live DuckDB 2.0.1 & SQLite 3.53.1 IEEE-754 float folding & `simplify_equality` silent wrong results (`CAST(0.1 AS DOUBLE) + CAST(0.2 AS DOUBLE) = CAST(0.3 AS DOUBLE)`, `1e-1 + 2e-1 = 3e-1`, `1e0 / 3e0 * 3e0 = 1e0`, `1e308 * 2 = 1e308 * 3`, `WHERE x + 1e20 = 1e20`, `WHERE x + 0.1 > 0.3`, SQLite `(1e0 + 1e0) / 3`).
2. **`OPT-TYPE-1`** (`annotate_types.py` + `canonicalize.py`, 0 dialect files): Fix live DuckDB 2.0.1 & SQLite 3.53.1 parameterized `DECIMAL(p,s)`/`VARCHAR(n)` & incompatible-type coercion `CAST` stripping (`CAST(a * b AS DECIMAL(10, 2))`, `CAST(d + f AS DECIMAL(10, 2))`, `CASE`/`COALESCE`/`GREATEST`/`UNION ALL` scale loss, SQLite `CAST(s + 1 AS INT)` & `IIF`, plus `DATE(d, tz/mod)`).
3. **Perf Pass** (deferred until initial optimizer correctness commits land): `Expr.copy()`/`__deepcopy__` + `Expr.__init__`/`update_positions` + `Generator` micro-wins verified via `bench_opt_perf.py` SHA-256 identity gate.
