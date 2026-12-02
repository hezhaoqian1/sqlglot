# HELPER_BRIEF.md — SQLGlot Optimizer & Performance Team (`oss-sqlglot-2`)

**Last Updated**: 2026-12-02 19:33 +08:00
**Branch**: `ai-lab/sqlglot-optimizer` (synced with `ai-lab/sqlglot-hardening` @ `9095c90` pending merge, HEAD `fd594e3`+)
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
| Optimizer Red-Team Auditor/Reviewer | `opt-reviewer-agent` | `1237bc70-c8c8-45e4-befd-f41f2fabd5a5` | Read-only pre-commit `git diff` review (`APPROVE` / `REQUEST_CHANGES`) + deep optimizer/executor semantic audits |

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
- **`T1-1` (`NEW-1` + SQLite cast a/c)** & **`T1-5` (`NEW-4`)** *(DONE — Commit `48b0132`, `OPT-TYPE-1`)*: `annotate_types.py` + `canonicalize.py` parameterized scalar precision/scale/length preservation (`DECIMAL`/`VARCHAR`/`CHAR`/`BINARY`, 16 param-changing funcs, bare default-parameterized `CAST`), SQLite flexible-typing storage classes (`TEXT+NUM`, `IIF`/`CASE`/`COALESCE`/`UNION`, mixed `DATE+TIME`, bitwise `BIGINT`, `Mod` `UNKNOWN`), and `DATE()`/`TIMESTAMP()`/`zone`/`format`/modifier guards.
- **`T1-2` (`W4-8`)** & **`T1-3` (`NEW-2`)** *(DONE — Commit `ae0b5ea`, `OPT-FLOAT-1`)*: `canonicalize` exact-decimal cast preservation + `simplify` IEEE-754 float folding, `simplify_equality`, range comparison, non-associative reassociation, SQLite INT64/flexible-typing, and `1e-325` underflow guards. *(Follow-up leads logged: Redshift `>= 10**38` `DOUBLE`-typed int literal in `_simplify_binary`; opt-in `propagate_constants(constant_propagation=True)` on `DOUBLE NOT NULL`.)*
- **`T1-4` (`NEW-3`)** & **`NEW-6`** *(DONE — Commit `f1dd8cc`, `OPT-ROW-1`)*: Preserved whole-row `exp.TableColumn` references across all 8 optimizer passes (`qualify_columns`, `pushdown_projections`, `merge_subqueries`, `eliminate_subqueries`, `unnest_subqueries`, `pushdown_predicates`, `optimize_joins`, `helpers`), incl. `HAVING`/`QUALIFY` outer alias vs column precedence, `LATERAL`/implicit-lateral derived tables, `SEMI`/`ANTI` `ON` scoping, `cte_scopes`, `EXISTS + GROUP BY ALL`, and `decorrelate` `other_key` guards.
- **`T1-6` (`NEW-5`)** *(DONE — Commit `fd594e3`, `OPT-UNNEST-1`)*: `unnest_subqueries` dialect-safe `ARRAY_AGG`/`ARRAY_ANY`/`ARRAY_ALL`/`STRUCT` capability checks (across 18+ dialects incl. SQLite/DuckDB/Postgres/Spark/BigQuery/ClickHouse/Teradata/Presto/Trino), `NOT LIKE ALL`/`ESCAPE`/Postgres `OPERATOR(...)` preservation, 3VL `NOT EXISTS`/`SELECT EXISTS` guard, case-insensitive `_find_lambda_var`, and deduplicated multi-outer-col predicates.

### Tier 2 — Runtime Crashes (Optimizer)
- **`OPT-QUAL-1`** *(DONE — Commit `c1de770`)*: shadowed outer alias qualification crash on correlated columns across `qualify_columns`, `unnest_subqueries`, `pushdown_predicates`, `optimize_joins`, `eliminate_joins`, and `merge_subqueries`.
- **`OPT-QUAL-2`**: `Resolver.get_source_columns` & `annotate_types` ignore `lateral_sources` (crashes `qualify()` & `optimize()` on `LATERAL` referencing preceding table/CTE column alias list).
- **`AUD3-6(a)/(d)`**: `Scope.columns` omits `cte_scopes` (must propagate to `scope.parent`, bypassing local `FROM`, to prevent misbinding!).
- **`AUD3-6(c)`** *(DONE — Commit `fd594e3`, `OPT-UNNEST-1`)*: `unnest_subqueries` enforces direct-source visibility (`_visible_source_aliases`, locked comma-join boundaries, `SEMI`/`ANTI` RHS, `LATERAL`/`LATERAL VIEW`, TVF/`join.this`, no-`FROM`, multi-column correlated `IN`).
- **`NEW-6`** *(DONE — Commit `f1dd8cc`, `OPT-ROW-1`)*: `merge_subqueries` preserves derived tables referenced as whole-row `TableColumn` and avoids external `TableColumn` capture during inner source renaming.
- **`AUD3-6(b)`, `AUD3-7a/b`, `W4-11`**: `Window` alias expansion in `QUALIFY`/`GROUP BY`, named `WINDOW` alias expansion, multiple unaliased UDTFs, `ORDER BY (SELECT alias)`.

### Execution Layer (`sqlglot/executor/`, `sqlglot/planner.py`, `sqlglot/generators/python.py`)
- **`EXEC-1`–`EXEC-4`** *(DONE — Commit `de7ccaa`)*: Same-table `UNION`/`INTERSECT`/`EXCEPT` step-identity resolution + `sortable()` keys for `ARRAY`/`MAP`/`NaN`, `HAVING` without `GROUP BY` (incl. empty tables, `Window`/`FILTER` preservation, `CONSTANTS` & bare-name collision guards), `LEFT SEMI`/`LEFT ANTI` joins across hash & nested-loop, and `_OrderedKey`/`sortable()` for `GROUP BY`/`DISTINCT`/`ORDER BY` with `NULL`/`NaN`/nested types.
- **`EXEC-5` & `EXEC-6`** *(DONE — Commit `8ba255e`)*: `generators/python.py` (`CASE` single-eval 3VL, parameterized/non-`DType` `CAST`, `BETWEEN SYMMETRIC`, `DATEDIFF` `WeekStart`/`Var`/3-state `date_part_boundary`, `STRUCT` `PropertyEQ`, unary `NEG`/`POS`/`BITWISENOT`), `executor/env.py` (`RIGHT(s, 0)`, `CONCAT_WS`, `ARRAYANY`/`ARRAYALL` 3VL, `BETWEEN` 3VL + NumPy `np.bool_` safety, `DATEDIFF` full units/`WEEK(<DAY>)`/boundary vs elapsed, `STRUCT` preserving `None` values, `TIMESTRTOTIME` date/datetime), `planner.py` (`Aggregate` colliding aliases & `DISTINCT` duplicate output aliases + `ORDER BY` `walk_in_scope`), `executor/python.py` (`sort()` `column_range` isolation).

### Performance Track (`opt-reviewer-agent` auditing correctness traps now)
- **`PERF-1`**: `expressions/core.py` (`Expr.__deepcopy__` 60% of `sql()`, `Expr.__init__`, `_set_parent`, `update_positions`).
- **`PERF-2`**: `parser.py:7232` (`_parse_types` `1.00s` self-time for 5,944 calls) + `generator.py` (`sql()`, `expressions()`, `literal_sql()`, `binary()`).
- **`PERF-3`**: `pushdown_predicates` / `simplify` (`86.6%` of `large_optimize`).

---

## 6. Completed Commits on `ai-lab/sqlglot-optimizer`

| # | Commit | Scope | Summary & Live Verification |
| :---: | :--- | :--- | :--- |
| 1 | `c1de770` | `OPT-QUAL-1` (9 core files + 1 lab regression test) | Preserved shadowed outer correlated columns (`WHERE`, `HAVING`, `QUALIFY`, `ORDER BY`, `DISTINCT ON`, TVF/`LATERAL`, struct dot/star) across `qualify_columns`, `helpers`, `unnest_subqueries`, `pushdown_predicates`, `optimize_joins`, `eliminate_joins`, `merge_subqueries`, plus `CYCLIC_SELF_ALIAS_SHADOWS_OUTER` on `DuckDB`. Live verified on DuckDB 2.0.1 & SQLite 3.53.1; `opt-reviewer-agent` `APPROVE`; full `unittest` **2,380/2,380 OK**, `ruff` 0, `mypy` 0 (399 files). |
| 2 | `dec59fe` | `tests/lab/test_opt_diff_fuzzer.py`, `benchmarks/lab/bench_opt_perf.py`, `HELPER_BRIEF.md` | Added multi-type DuckDB 2.0.1 / SQLite 3.53.1 / `sqlglot.executor` optimizer differential fuzzer (15 query families, per-pass bisector, `ddmin`, 7/7 deterministic smoke tests in 0.46s) + 6-phase pure-Python perf benchmark (`bench_opt_perf.py`, SHA-256 identity) + `HELPER_BRIEF.md`. Merged to `ai-lab/sqlglot-hardening` (`4324b83`). |
| 3 | `ae0b5ea` | `OPT-FLOAT-1` (`canonicalize.py`, `simplify.py`, `test_regressions_optimizer_opt_float_1_ieee754.py`) | Fixed live DuckDB 2.0.1 (98 cases), SQLite 3.53.1 (60+ cases), Postgres, and Oracle silent wrong results from IEEE-754 float folding, `CAST(0.1 AS DOUBLE)` stripping (incl. CTE/subquery/`VALUES`/`UNNEST`/`LATERAL`/`PIVOT`), `simplify_equality` / `_simplify_comparison` / `simplify_literals` / `simplify_parens` non-associative rewrites, SQLite flexible-typed `INTEGER` & INT64 overflow, and `always_true(1e-325)` underflow. Merged to `ai-lab/sqlglot-hardening` (`31233ca`). |
| 4 | `dd95381` | `PERF-1` (`sqlglot/expressions/core.py`, `test_regressions_opt_perf_1_expr_core.py`) | Pure-Python + mypyc-clean optimization of `Expression.copy()`/`__deepcopy__()`, `Expression.__hash__()`, `Expr.__init__()`, and `update_positions()`. **46/46 SHA-256 MATCH**; interleaved A/B: hashed `copy()` **1.21x–1.70x**, `__hash__()` **1.15x–1.32x**, `update_positions()` **1.25x**, `__init__()` **1.20x–1.31x**. Merged to `ai-lab/sqlglot-hardening` (`9f9b7a5`). |
| 5 | `494689a` | `PERF-2` (`sqlglot/parser.py`, `test_regressions_opt_perf_2_parser.py`) | O(1) `_SET_OP_START_TOKENS` / `_HAS_CUSTOM_JOIN_PARTS` set-op early exit + 34-dialect-guarded delimiter-terminated bare `NUMBER`/`STRING` literal fast paths (`_ALLOW_FAST_LITERAL` + `_ALLOW_FAST_{EXPR,VALUE,IN}_CSV` in `Parser.__init_subclass__`, `_parse_expr_csv`). **46/46 SHA-256 MATCH**; interleaved A/B (pure parse / end-to-end `parse_one`): `large_in` 232.6→55.2ms (**4.21x**) / **1.56x**, `massive_in_list` 299.3→75.1ms (**3.98x**) / **1.64x**, `massive_values` 226.5→72.9ms (**3.11x**) / **1.43x**, `many_numbers` 50.2→16.5ms (**3.04x**) / **1.77x**, `values` 218.4→81.0ms (**2.70x**) / **1.38x**, `analytical_10k` 399.5→357.2ms (**1.12x**). `opt-reviewer-agent` (`8e609c21`) `APPROVE`; full `unittest` **2,420/2,420 OK** (261.0s), `ruff` 0, `mypy` 410 files 0. Merged to `ai-lab/sqlglot-hardening` (`caacf85`). |
| 6 | `3f429e8` | `PERF-3` (`sqlglot/generator.py`, `test_regressions_opt_perf_3_generator.py`) | Optimized `Generator` hot paths (`sql()` non-recursive `key=` + guarded `maybe_comment`, `column_parts()` 1–2 part fast path, `identifier_sql()` `can_quote`/`.lower()`/`_replace_line_breaks` short-circuits, `literal_sql()`/`escape_str()` `_simple_literal_escape` + lazy per-instance `str.translate` tables + safe non-`str` `this`, `binary()` non-chained fast path + per-iteration `node_op` isolation, `expressions()` non-pretty `sep.join` fast path, plus `_default_maybe_comment`/`_default_replace_line_breaks` subclass guards). **46/46 SHA-256 MATCH** (`generate_nocopy` geo-mean **1.414x** vs locked baseline); interleaved A/B vs HEAD (`copy=False`, 7 rounds): `large_in` 52.63→27.18ms (**1.94x**), `massive_in_list` 61.38→33.50ms (**1.83x**), `values` 56.41→31.65ms (**1.78x**), `massive_values` 59.16→34.09ms (**1.74x**), `many_numbers` 9.56→6.42ms (**1.49x**), `massive_case_when` 37.92→25.95ms (**1.46x**), `analytical_10k` 175.88→133.62ms (**1.32x**), `massive_projection` 91.07→74.84ms (**1.22x**), `massive_in_list(mysql)` 128.39→114.67ms (**1.12x**), geo-mean **1.518x** (9/9 identical). `opt-reviewer-agent` (`8e609c21`) `APPROVE`; full `unittest` **2,440/2,440 OK** (332.7s), `ruff` 0, `mypy` 414 files 0. Merged to `ai-lab/sqlglot-hardening` (`664a256`, slashing mainline full `unittest` from `292.7s` to `198.3s`!). |
| 7 | `9b0ed9e` | `PERF-4` (`sqlglot/expressions/datatypes.py`, `sqlglot/optimizer/simplify.py`, `test_regressions_opt_perf_4_is_type_and_simplify.py`) | Zero-allocation `DataType.is_type()` fast path for `DType`/`DataType` + `simplify.py` hot paths (`_comparable_datetimes` pure `extract_date` before `_is_zoned_temporal`, one-pass re-entrant `_has_nondet` + lazy duplicate-only nondet in `uniq_sort`, `annotate_types_on_change` pointer check & `simplify_connectors` fast path, reused `__slots__` `Gen` with `_GEN_FAST_DISPATCH` & direct `sqls.append`). **46/46 SHA-256 MATCH** (`large_optimize` 773.39→547.00ms **1.414x** vs locked baseline, `generate_nocopy` cumulative geo-mean **1.469x**); interleaved A/B vs `4c5cab6`: `large_optimize` 856.49→564.90ms (**1.52x / -34.0%**), `tpch_opt_22` 765.45→662.03ms (**1.16x / -13.5%**), `massive_projection (gen_nocopy)` 61.94→42.14ms (**1.47x / -32.0%**), `Gen.gen` 2.69→1.77ms (**1.52x**), `DataType.is_type` 20k 246.93→14.41ms (**17.13x**). Live DuckDB 2.0.1 & SQLite 3.53.1 OK; `opt-reviewer-agent` (`8e609c21`) 1-round `APPROVE`; full `unittest` **2,456/2,456 OK** (277.5s), `ruff` 0, `mypy` 417 files 0. Merged to `ai-lab/sqlglot-hardening` (`61f550e`, 33-dialect AST gate down to `8.45s`!). |
| 8 | `48b0132` | `OPT-TYPE-1` (`sqlglot/optimizer/annotate_types.py`, `sqlglot/optimizer/canonicalize.py`, `test_regressions_optimizer_opt_type_1_cast_precision.py`) | Fixed live DuckDB 2.0.1 & SQLite 3.53.1 silent wrong results & crashes (0 dialect files): parameterized scalar precision/scale/length preservation across `_maybe_coerce`, binary arithmetic, promotion, and 16 param-changing funcs (`Concat`/`ConcatWs`/`DPipe`/`Pad`/`Stuff`/`Substring`/`Left`/`Right`/`Repeat`/`RegexpReplace`/`Replace`/`Trim`/`Round`/`Trunc`/`Floor`/`Ceil`); bare default-parameterized `CAST(... AS DECIMAL/CHAR/BINARY)` preservation; SQLite flexible-typing storage classes (`TEXT+NUM`, `IIF`/`CASE`/`COALESCE`/`UNION`, mixed `DATE+TIME`, bitwise `BIGINT`, `Mod` `UNKNOWN`); and `DATE()`/`TIMESTAMP()`/`zone`/`format`/modifier guards. `opt-reviewer-agent` (`8e609c21`) 2-round `APPROVE`; full `unittest` **2,467/2,467 OK** (197.2s), `ruff` 0, `mypy` 419 files 0. Merged to `ai-lab/sqlglot-hardening` (`34bdb5f`). |
| 9 | `6807c30` | `PERF-5` (`sqlglot/expressions/core.py`, `test_regressions_opt_perf_5_expr_copy.py`) | Optimized `Expr.copy()` with mypyc-safe `cls.__new__(cls)` fast allocation (`_fast_copy`/`_fast_primitive_copy` ClassVars), flat `stack: list[Expr]` (halving GC-tracked tuples), zero-stack root primitive fast path, monomorphic `Identifier`/`Literal` leaf inlining guarded by exact 1/2-key immutable shape checks, and zero-tuple `_meta` value scan. **46/46 SHA-256 MATCH** (5-cut cumulative vs locked baseline: `generate_nocopy` **1.736x**, `optimize` **1.591x**, `transpile` **1.432x**, `generate_copy` **1.398x**, `parse` **1.358x**); interleaved A/B vs `1a090a3`: pure `copy()` CPU **1.107x** (1.07x–1.17x), pure `copy()` normal GC **1.479x** (`massive_in_list` **4.16x**), default `ast.sql(copy=True)` **1.277x** (`massive_in_list` **2.97x**, `massive_values` **1.17x**). `opt-reviewer-agent` (`8e609c21`) 2-round `APPROVE`; full `unittest` **2,487/2,487 OK** (**152.4s**!), `ruff` 0, `mypy` 423 files 0. Merged to `ai-lab/sqlglot-hardening` (`42641a3`). |
| 10 | `6763a20` | `PERF-6` (`sqlglot/optimizer/{scope,merge_subqueries,pushdown_predicates,qualify_columns,helpers}.py`, `test_regressions_opt_perf_6_scope_walk.py`) | Added cached `Scope.joins`, collapsed 3 boundary checks into `_SCOPE_BOUNDARY_TYPES`, replaced generator-backed `Scope._collect` with direct stack DFS `_collect_walk`, added exact-shape scalar `Identifier`/`Literal`/`Column` fast skips in `_collect_walk`/`walk_in_scope`/`find_all_in_scope`, eliminated nested generator hops in `find_all_in_scope`, reused `scope.joins` & single-pass `find_all_in_scope` across `merge_subqueries`/`pushdown_predicates`/`qualify_columns`/`helpers`. **46/46 SHA-256 MATCH** (`large_optimize` 773.39→435.64ms **1.775x** cumulative vs locked baseline; `tpch_opt_22` SHA-256 identical); interleaved A/B vs `b8eb1e0`: `large_optimize` 507.81→425.90ms (**1.19x / -16.1%**), `tpch_opt_22` 538.83→460.29ms (**1.17x / -14.6%**), geo-mean **1.181x (+18.1%)**; `find_all_in_scope(Column)` **1.70x**, `build_scope+collect` **1.30x**, `walk_in_scope` **1.29x**. `opt-reviewer-agent` (`8e609c21`) 1-round `APPROVE`; full `unittest` **2,496/2,496 OK** (176.6s), `ruff` 0, `mypy` 425 files 0. Merged to `ai-lab/sqlglot-hardening` (`38cded5`). |
| 11 | `de7ccaa` | `EXEC-1..4` (`sqlglot/planner.py`, `sqlglot/executor/{python,env,context}.py`, `test_regressions_opt_exec_1_planner_and_executor.py`) | Fixed 4 high-impact execution/planner bugs (0 dialect files, 0 optimizer files): `SetOperation` `left_step`/`right_step` step-identity resolution + `sortable()` row keying (`ARRAY`/`MAP`/`NaN`), `HAVING` without `GROUP BY` (incl. empty tables, `_find_aggregate_roots` preserving `Window.this` & `Filter`/`WithinGroup`, `replace_group_refs` skipping `CONSTANTS` & disambiguating bare names), `LEFT SEMI`/`LEFT ANTI` joins across hash & nested-loop, and `_OrderedKey`/`sortable()` for `GROUP BY`/`DISTINCT`/`ORDER BY` with `NULL`/`NaN`/nested types. Live DuckDB 2.0.1 verified (85+ cases); `opt-reviewer-agent` (`1237bc70`) 2-round `APPROVE`; full `unittest` **2,509/2,509 OK** (171.6s), `ruff` 0, `mypy` 429 files 0. Merged to `ai-lab/sqlglot-hardening` (`903e0d5`). |
| 12 | `f1dd8cc` | `OPT-ROW-1` (`sqlglot/optimizer/{helpers,qualify_columns,pushdown_projections,merge_subqueries,eliminate_subqueries,unnest_subqueries,pushdown_predicates,optimize_joins}.py`, `test_regressions_optimizer_opt_row_1_table_column.py`) | Preserved whole-row `exp.TableColumn` references across the full optimizer pipeline (`T1-4` + `NEW-6`, 0 dialect files, 0 upstream test edits): `enclosing_semi_join` (`arg_key == "on"`) + `external_table_column_names` (`cte_scopes` + derived-table preceding non-semi siblings), `_qualify_table_column` & `_has_outer_table_source` (`HAVING`/`QUALIFY` outer column vs table alias precedence on DuckDB/Postgres/BigQuery), `pushdown_projections` whole-row source resolution (CTE shadowing, 1/2-level correlated, `LATERAL`/implicit-lateral derived tables, `GROUP BY ALL`), `merge_subqueries` `_has_table_column_ref` & exact-visibility `_table_column_binds_to_inner_scope` during inner-source rename, `eliminate_subqueries` / `unnest_subqueries` (`GROUP BY ALL` + `other_key` local `TableColumn`) / `pushdown_predicates` / `optimize_joins` guards. Live DuckDB 2.0.1 verified (60+ differential cases + Postgres/BigQuery + 6 positive controls); `opt-reviewer-agent` (`1237bc70`) 3-round `APPROVE` (caught 6 live bugs before commit!); full `unittest` **2,530/2,530 OK** (**132.0s**!), `ruff` 0, `mypy` 433 files 0. Merged to `ai-lab/sqlglot-hardening` (`8f9e44b`). |
| 13 | `8ba255e` | `EXEC-5..6` (`sqlglot/executor/{env,python}.py`, `sqlglot/generators/python.py`, `sqlglot/planner.py`, `test_regressions_opt_exec_2_env_and_python_gen.py`) | Fixed `PythonGenerator` + executor builtins 3VL + planner/executor alias & sort collisions (0 SQL dialect files, 0 optimizer files, 0 upstream test edits): single-eval short-circuit 3VL simple `CASE`, parameterized/non-`DType` `CAST`, `RIGHT(s, 0)`, `CONCAT_WS` NULL skipping, `ARRAYANY` 3VL & new `ARRAYALL`, `BETWEEN` / `BETWEEN SYMMETRIC` 3VL + NumPy `np.bool_` safety across all comparison ops, full-unit `DATEDIFF` (`exp.WeekStart`, `WEEK(<DAY>)`, `'w'`, 3-state `date_part_boundary` across DuckDB/Snowflake/BigQuery/T-SQL/Presto) + `TIMESTRTOTIME` date support, `STRUCT` `PropertyEQ` preserving `None` values, unary `NEG`/`POS`/`BITWISENOT`, `Aggregate` colliding aliases, `DISTINCT` duplicate aliases + reserved `_d*` + `ORDER BY` `walk_in_scope`, and `sort()` `column_range` isolation. Live DuckDB 2.0.1 + cross-dialect verified (incl. TPC-H/TPC-DS); `opt-reviewer-agent` (`1237bc70`) 2-round `APPROVE`; full `unittest` **2,555/2,555 OK** (173.4s), `ruff` 0, `mypy` 437 files 0. Merged to `ai-lab/sqlglot-hardening` (`f8fd96b`). |
| 14 | `fd594e3` | `OPT-UNNEST-1` (`sqlglot/optimizer/unnest_subqueries.py`, `test_regressions_optimizer_opt_unnest_1_all_and_decorrelate.py`) | Hardened `unnest_subqueries` scoping (`AUD3-6(c)`), dialect-safe array/struct unnesting (`T1-6`), and quantified AST generation (strictly 1 core optimizer file, 0 dialect/generator/parser files, 0 upstream test edits): `_visible_source_aliases` (grandparent, `SEMI`/`ANTI` RHS, `LATERAL`/`LATERAL VIEW`, TVF/`join.this`, locked comma-join boundaries, no-`FROM`, multi-column `IN`); dialect capability checks (`_supports_array_any`/`_supports_array_all`/`_supports_named_struct` across 18+ dialects incl. SQLite, DuckDB, Postgres, Spark/Databricks, BigQuery, ClickHouse, Teradata, Presto/Trino/Athena/Dune); `_rebuild_quantified_op` preserving `negate`/`operator` + `exp.Escape`/`exp.Is` guards; direct AST builders + `exp.Identifier`/`exp.Dot` lambda nodes + case-insensitive `_find_lambda_var`; monotonic filter guard for non-EQ `EXISTS`; `seen_predicates` deduplication preventing `copy=False` AST DAG corruption. Live DuckDB 2.0.1 + SQLite 3.53.1 + `sqlglot.executor` + 18-dialect verified; `opt-reviewer-agent` (`1237bc70`) 2-round `APPROVE` (caught 7 blocking bugs before commit!); full `unittest` **2,575/2,575 OK** (166.8s), `ruff` 0, `mypy` 439 files 0. |

### Locked Pre-Perf Baseline (`bench_opt_perf.py --runs 5 --require-pure-python`, saved in `scratch/perf_baseline_pre_opt.json`)

| Workload | Tok med (ms) | Parse med (ms) | GenCopy med (ms) | GenNoC med (ms) | Transpile med (ms) | Opt med (ms) | SQL SHA-256 (16) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | :--- |
| `analytical_10k` | 141.11 | 866.46 | 517.36 | 107.31 | 898.51 | — | `ffc4825d34c153e9` |
| `massive_in_list` | 98.04 | 387.95 | 134.58 | 33.42 | 544.36 | — | `225a2fb759dc459c` |
| `massive_values` | 87.14 | 392.17 | 153.97 | 31.96 | 458.11 | — | `a14107a73a5377ee` |
| `massive_projection` | 72.32 | 347.09 | 189.75 | 50.17 | 368.22 | — | `d9c6207585898237` |
| `large_in` | 128.38 | 428.04 | 154.16 | 34.85 | 462.51 | — | `4a5c31273fb926cc` |
| `values` | 132.33 | 437.69 | 200.86 | 42.11 | 631.59 | — | `71b4453fc3169a35` |
| `many_numbers` | 25.30 | 106.54 | 28.12 | 9.65 | 116.41 | — | `1538d532e5b8a2cf` |
| `tpch` | 0.61 | 1.88 | 1.40 | 0.93 | 5.16 | — | `10201b11c4310054` |
| `large_optimize` | 2.50 | 10.59 | 6.67 | 2.65 | 13.23 | 773.39 | `275d7ec2376eb8ea` |

### Background Fuzzing Log (`test_opt_diff_fuzzer.py`)
- **Wave 1** (seeds `1337`/`2026`/`9999`, ~7,500 live checks): 0 DuckDB/SQLite silent wrong results in default templates; found 4 optimizer crash/invalid-SQL bugs (SQLite `unnest_subqueries` `ARRAY_AGG`/`ARRAY_ANY`, DuckDB `st.*`, DuckDB `VALUES` `col0`, SQLite `VALUES` `column1`) + 8 `sqlglot.executor` bugs. Targeted P0 probes uncovered 12 live DuckDB/SQLite silent wrong results (`OPT-FLOAT-1` fixed, `OPT-TYPE-1` queued) + whole-row `TableColumn` `merge_subqueries` crash.
- **Wave 2** (`--cases 400 --seed 20261202`, 394 DuckDB + 385 SQLite): 0 new silent wrong results; reproduced 3 of the known 4 crash bugs above.
- **Waves 3 & 4** (`--cases 400 --seed 20261203` + `--cases 200 --seed 20261204 --check-passes`, 592 DuckDB + 578 SQLite = 1,170 live queries incl. `constant_propagation`/`coalesce_simplification`): 0 new silent wrong results, 0 new crash bugs.

### Active Performance Cuts (One Cut = One Commit, Before/After Numbers + SHA-256 Identity)
1. **Cut 1 (`PERF-1`, DONE — Commit `dd95381`, `sqlglot/expressions/core.py`)**: Fast `Expr.copy()`/`__deepcopy__` + `__hash__` + `__init__` + `update_positions` (46/46 SHA-256 MATCH, **1.21x–1.70x** `copy()`, **1.15x–1.32x** `__hash__()`, **1.25x** `update_positions()`, **1.20x–1.31x** `__init__()`). Merged to mainline (`9f9b7a5`).
2. **Cut 2 (`PERF-2`, DONE — Commit `494689a`, `sqlglot/parser.py`)**: O(1) `_SET_OP_START_TOKENS` early exit + 34-dialect-guarded delimiter-terminated bare `NUMBER`/`STRING` literal fast path (46/46 SHA-256 MATCH, **2.70x–4.21x** pure parse & **1.38x–1.77x** end-to-end `parse_one` on literal-heavy queries, **1.12x** on `analytical_10k`). Merged to mainline (`caacf85`).
3. **Cut 3 (`PERF-3`, DONE — Commit `3f429e8`, `sqlglot/generator.py`)**: `sql()` / `column_parts()` / `identifier_sql()` / `literal_sql()` / `escape_str()` / `binary()` / `expressions()` hot paths + custom-subclass override guards (46/46 SHA-256 MATCH, interleaved same-process A/B **1.12x–1.94x**, geo-mean **1.518x** across 9 workloads). Merged to mainline (`664a256`).
4. **Cut 4 (`PERF-4`, DONE — Commit `9b0ed9e`, `datatypes.py` + `simplify.py`)**: Zero-allocation `DataType.is_type()` + `_comparable_datetimes` + one-pass re-entrant `_has_nondet` + reused `Gen` (46/46 SHA-256 MATCH, interleaved A/B: `large_optimize` **1.52x / -34.0%**, `tpch_opt_22` **1.16x / -13.5%**, `massive_projection gen_nocopy` **1.47x / -32.0%**, `DataType.is_type` **17.13x**).
5. **Next High-ROI Cuts**:
   - **Optimizer Correctness (`OPT-TYPE-1`, DONE — Commit `48b0132`, `annotate_types.py` + `canonicalize.py`)**: Live DuckDB/SQLite verified, `APPROVE`, 2,467/2,467 OK (197.2s). Merged to mainline (`34bdb5f`).
   - **Perf Cut 5 (`PERF-5`, DONE — Commit `6807c30`, `expressions/core.py`)**: `Expr.copy()` `__new__` fast allocation + flat stack + exact-shape monomorphic `Identifier`/`Literal` leaf inlining (46/46 SHA-256 MATCH; pure `copy()` CPU **1.107x** / normal GC **1.479x**; `generate_copy` **1.277x**). Merged to mainline (`42641a3`).
   - **Perf Cut 6 (`PERF-6`, DONE — Commit `6763a20`, `optimizer/{scope,merge_subqueries,pushdown_predicates,qualify_columns,helpers}.py`)**: Cached `Scope.joins` + direct stack `_collect_walk` / `find_all_in_scope` + `_SCOPE_BOUNDARY_TYPES` + exact-shape scalar leaf skipping (46/46 SHA-256 MATCH; interleaved A/B: `large_optimize` **1.19x**, `tpch_opt_22` **1.17x**, geo-mean **1.181x**; `large_optimize` cumulative **1.775x** vs locked baseline).
   - **Next — Optimizer & Execution Layer Correctness**:
     1. **`EXEC-1..4`** *(DONE — Commit `de7ccaa`, merged `903e0d5`)*: `planner.py` + `executor/{python,env,context}.py` (2,509/2,509 OK).
     2. **`OPT-ROW-1` (`T1-4` + `NEW-6`)** *(DONE — Commit `f1dd8cc`, merged `8f9e44b`)*: Whole-row `TableColumn` across 8 optimizer passes (2,530/2,530 OK in 132.0s).
     3. **`EXEC-5` + `EXEC-6`** *(DONE — Commit `8ba255e`, merged `f8fd96b`)*: `executor/{env,python}.py` + `generators/python.py` + `planner.py` (2,555/2,555 OK in 173.4s).
     4. **`OPT-UNNEST-1` (`T1-6` + `AUD3-6(c)` + dialect-safe unnesting)** *(DONE — Commit `fd594e3`)*: `sqlglot/optimizer/unnest_subqueries.py` (2,575/2,575 OK in 166.8s).
     5. **`OPT-QUAL-2` + `AUD3-6(a)/(b)/(d)`** *(NEXT)*: `sqlglot/optimizer/{resolver,scope,qualify_columns,annotate_types}.py`.
     6. **`AUD3-7a/b` + `W4-11` + DuckDB/SQLite `VALUES` default col names**: `qualify_columns.py` / `scope.py`.

## 7. Subagent Rotation Handoffs (Per `SUBAGENT_POLICY.md`)

### `opt-reviewer-agent` Handoff #2 (2026-12-02 14:13 +08:00 — Rotated After 316k Context + 2 Consecutive Stream EOF Stalls)
- **Retired session**: `8e609c21-4fb7-40f7-8b20-0c459db84db6` (approved `OPT-FLOAT-1`, `PERF-1`, `PERF-2`, `PERF-3`, `PERF-4`, `OPT-TYPE-1`, `PERF-5`, `PERF-6`; hit 316k uncached context + 2 consecutive `stream reading error: unexpected EOF` errors + 10-min stall on `EXEC-1..4` review).
- **Completed & Merged to Mainline (`ai-lab/sqlglot-hardening` @ `38cded5`)**:
  - `OPT-QUAL-1` (`c1de770`), `OPT-FLOAT-1` (`ae0b5ea`), `PERF-1` (`dd95381`), `PERF-2` (`494689a`), `PERF-3` (`3f429e8`), `PERF-4` (`9b0ed9e`), `OPT-TYPE-1` (`48b0132`), `PERF-5` (`6807c30`), `PERF-6` (`6763a20`) — ALL approved & merged cleanly to `ai-lab/sqlglot-hardening` (`38cded5`, 0 unmerged commits).
- **Immediate Review Target (Working Tree — `EXEC-1..4`, ONLY 5 files, 0 dialect files, 0 optimizer files)**:
  1. `D:\oss-labs\sqlglot-2\sqlglot\planner.py`
  2. `D:\oss-labs\sqlglot-2\sqlglot\executor\python.py`
  3. `D:\oss-labs\sqlglot-2\sqlglot\executor\env.py`
  4. `D:\oss-labs\sqlglot-2\sqlglot\executor\context.py`
  5. `D:\oss-labs\sqlglot-2\tests\lab\test_regressions_opt_exec_1_planner_and_executor.py`
- **Key Red-Team Leads Spotted Before Stall (Verify Rigorously!)**:
  - `planner.py` `extract_aggs()` / `replace_group_refs()`: check `GROUP BY <literal>` / positional constants colliding with scalar literals in `SELECT`/`HAVING` (e.g. `HAVING COUNT(*) > 1`), `FILTER (WHERE ...)` / `Window` / nested subqueries inside `extract_aggs()`, unqualified name collisions across joined tables, root-node replacement on parenthesized expressions, and `GROUP BY` vs global `HAVING` on empty tables.
  - `planner.py` `SetOperation` + `executor/python.py`: `left_step`/`right_step` same-table/3-branch/unaliased CTE collisions, `None` fallback, `Counter`/set unhashable/NULL/NaN handling.
  - `executor/python.py` `SEMI`/`ANTI` joins: duplicate RHS matches, `NULL = NULL` non-matching, residual non-equi `ON`, pure non-equi nested-loop, empty LHS/RHS, no RHS column leakage into `column_ranges`, `RIGHT`/`FULL` `SEMI`/`ANTI` raising `ExecuteError`.
  - `executor/env.py` + `context.py` `_OrderedKey` / `sortable` / `ordered`: `ASC`/`DESC` x `NULLS FIRST`/`NULLS LAST`, `None`, `NaN`, `bool` vs `int`, `list`/`tuple`/`dict` (including `None` dict keys).
- **Guardrails**: Strictly READ-ONLY (`EnableWriteTools: false`); send decisive `VERDICT: APPROVE` or `VERDICT: REQUEST_CHANGES` (with exact `file:line` checklist) via `send_message` to `8f6c8cec-6d2f-43d6-8704-c2f6aa1dff41`; zero `# type: ignore`, zero `typing.Protocol`, zero upstream test weakening, zero edits to `canonicalize.py`/`annotate_types.py`/`parser.py`/dialect files while `oss-sqlglot` finishes `AUDIT-6~8`.

### `opt-reviewer-agent` Handoff #1 (2026-12-02 04:30 +08:00 — Rotated on Context Compaction + 14-Min Stall)
- **Retired session**: `e8a79f64-13aa-47fa-8e36-0c525856b752` (hit 509k token auto-compaction at 04:14, stalled 14 min in `thinking` on `OPT-FLOAT-1` re-review).
- **Completed & Merged to Mainline (`ai-lab/sqlglot-hardening` @ `4324b83`)**:
  - `c1de770` (`OPT-QUAL-1`): Shadowed outer correlated column preservation across `qualify_columns`, `helpers`, `unnest_subqueries`, `pushdown_predicates`, `optimize_joins`, `eliminate_joins`, `merge_subqueries`, `dialect.py`/`duckdb.py` (`CYCLIC_SELF_ALIAS_SHADOWS_OUTER`), plus `test_regressions_optimizer_opt_qual_1_shadowed_outer_alias.py`. Approved & merged.
  - `dec59fe`: `tests/lab/test_opt_diff_fuzzer.py`, `benchmarks/lab/bench_opt_perf.py`, `HELPER_BRIEF.md`. Approved & merged.
- **In Progress (Immediate Review Target — Working Tree)**:
  - **`OPT-FLOAT-1`** (3 files ONLY, 0 dialect files touched): `sqlglot/optimizer/canonicalize.py`, `sqlglot/optimizer/simplify.py`, `tests/lab/test_regressions_optimizer_opt_float_1_ieee754.py`.
  - Round 1 review (`e8a79f64`) issued `REQUEST_CHANGES` for 4 concrete items, all of which `opt-compiler-agent` (`38758620`) has now implemented and verified (207/207 targeted tests + `ruff` + `mypy` 0 issues):
    1. Removed eager dialect imports (`__mro__` class-name check precomputed once in `canonicalize()`, including `"Oracle"` in `_SCIENTIFIC_EXACT_DIALECTS`).
    2. `_collect_derived_sources` returns `(has_exact_literal, derived_aliases)` and includes `exp.Pivot` (unaliased `(SELECT 0.1 AS a)`, `(VALUES (0.1))`, `PIVOT`).
    3. `not dialect.SAFE_TO_SIMPLIFY_NUMERIC_EQUALITY` guards `_is_float_regroup`, `_is_non_associative_arithmetic`, `_simplify_comparison`, and signed 64-bit integer bounds (`BIGINT_MIN`/`BIGINT_MAX`) in `_simplify_binary`.
    4. `always_true` guards non-int numeric literals against float64 underflow (`float(val) == 0.0 -> False` — note: make sure `float()` is NEVER called on arbitrary-precision Python `int` to avoid `OverflowError`!), keeping `is_zero` exact.
- **Pitfalls & Next Track**:
  - Strict read-only boundary (`EnableWriteTools: false`), zero `# type: ignore`, zero upstream test weakening, zero uncoordinated dialect transpilation edits (owned by `oss-sqlglot`).
  - Immediately after `OPT-FLOAT-1` commits and we merge `ai-lab/sqlglot-hardening`, we begin one-cut-per-commit **Parse & Generate Performance** (`Cut 1: expressions/core.py` `Expr.copy()`/`__deepcopy__`/`__init__`/`update_positions`; `Cut 2: parser.py` `_parse_set_operations` + delimiter-terminated bare literal fast path; `Cut 3: generator.py` hot paths), verified against locked baseline `scratch/perf_baseline_pre_opt.json` with SHA-256 byte-for-byte identity.
- **Verification commands**: `.venv/Scripts/python.exe -m unittest tests.lab.test_regressions_optimizer_opt_float_1_ieee754 tests.test_optimizer`, `.venv/Scripts/ruff.exe check .`, `.venv/Scripts/mypy.exe sqlglot tests`.
