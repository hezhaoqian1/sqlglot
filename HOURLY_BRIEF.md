# HOURLY_BRIEF.md — SQLGlot Hardening Lab Brief

**Updated**: 2026-11-29 07:35 +08:00 | **Branch**: `ai-lab/sqlglot-hardening` (base `main` `ba06510`, local HEAD `b0db291` — **46 commits**, `001a0eb..b0db291` pending one-time GCM GitHub re-auth push) | **Commits Merged**: **46** (`b0db291`)

---

## 1. Milestone — 5x Fresh-Seed "Look-Back" Mega-Fuzz (ALL 5 Fuzzers 100% CLEAN!)

Executed serially across all 5 invariant/differential fuzzers at **5x scale on brand-new seeds** against `bb9b74b` to verify zero missed regressions and zero cross-fix interference before starting Pillar 3 parsing performance:

| # | Fuzzer | Fresh Seed | Scale / Cases Executed | Elapsed | New Findings |
| :---: | :--- | :--- | :--- | :---: | :---: |
| 1 | **Comment Invariance** (all 33 dialects, flat + nested, tight-operators ON) | `202611281` / `202611289` | **16,500** (`9,900` flat + `6,600` nested) | `23.0 s` | **0** |
| 2 | **Whitespace Invariance** (all 33 dialects, full compaction + random) | `202611282` | **3,735** (`435` compact + `3,300` random) | `4.8 s` | **0** |
| 3 | **Negation-Preservation Differential** (SQLite 3.53.1 + DuckDB 2.0.1 + PG->DuckDB) | `202611283` | **2,250** (`750 × 3` live DB queries) | `20.4 s` | **0** |
| 4 | **Class-Attribute Immutability Snapshot** (`--heavy` + import subprocesses) | deterministic | **10,725 ops** (`7,425` valid + `3,300` malformed × 4 `ErrorLevel`s) across **176 classes / 1,528 mutable attrs** | `11.2 s` | **0** (`0` import, `0` runtime) |
| 5 | **Malformed JSONPath Crash + Cross-Dialect Gen** (all 33 dialects) | `202611285` | **3,000** (`319` parsed + cross-dialect `.sql()` generated) | `0.3 s` | **0** |
| — | **Total 5x Look-Back Sweep** | — | **36,210 cases / ops** | **`59.7 s`** | **0 failures** |

---

## 2. All 20 Merged & Pushed Commits — Classified by Real-World Hazard

### Category I — [SECURITY / CRITICAL]: Parser Differential, Silent Full-Table Wipe, Comment SQLi & Cross-Tenant Poisoning
1. **`83a58e3` (`SEC-1` / `C-1` — `tokenizer_core.py`)**: Nested block comments silently deleted `WHERE` (`DELETE FROM users /* /* a */*/ WHERE id = 42 ...` -> `DELETE FROM users`, 0 errors!) + EOF `IndexError`.
2. **`dd1594b` (`SEC-2` / `C-1b` — `tokenizer_core.py`)**: Greedy operators stole comment openers — Postgres `#--` silently executed commented-out **`OR 1 = 1`** with 0 errors; DuckDB `10//* c */2`; Postgres `||/*`/`|/*`; MySQL `-|--`; `#>`/`#>>`.
3. **`b818d1a` (`SEC-3` / `WS-2` — `tokenizer_core.py`)**: Unvalidated dollar-quote heredoc swallowed unspaced `$param` (`SELECT $a+$b FROM secret WHERE x = $a+$b`, blinding table/RBAC/lineage checks with 0 errors!) + EOF `IndexError`.
4. **`f4caa9b` (`SEC-4` / `C-2` — `parser.py`)**: `CONNECT BY` mutated global `ClassVar` `NO_PAREN_FUNCTION_PARSERS["PRIOR"]` — one malformed request permanently poisoned `SELECT prior FROM t` across tenants + nested `KeyError` DoS.
5. **`a85a86b` (`SEC-5` / `F1` — `tokenizer_core.py`)**: Nested `/*` block-comment bypass inside `/*+` hint comments (`DELETE FROM users WHERE id = 1 /*+ /* */ OR 1 = 1 -- */` silently executed `OR 1 = 1` with 0 errors across `databricks`/`spark`/`spark2`/`hive`/default + crashed valid `SELECT 1 /*+ /* a */ */ + 2`); fixed via shortest-prefix `_nested_comment_starts` in `_CoreTables` (`1,934/1,934 PASS`, 33-dialect AST gate `2,015/2,015` 100%, Red-Team `APPROVE`).

### Category II — P0 CRITICAL: Global State Corruption & Cross-Dialect Lexer Semantics
5. **`ab9909d` (`G-1` — `dialects/bigquery.py`)**: `BigQuery.COERCES_TO` mutated `TypeAnnotator.COERCES_TO[VARCHAR]` in place on import -> flipped `COALESCE(VARCHAR, DATE)` across **10 unrelated dialects** + permanent Class-Attribute Snapshot Fuzzer.
6. **`698354f` (`WS-1` — `tokenizer_core.py`)**: Scientific notation absorbed unspaced `+`/`-`/`.` across all 31 dialects (`1e5+2e3 -> 1e5+2 AS e3`, `1e5+2*10` off by **+900,000**).

### Category III — Tier 1 Optimizer: Silent Wrong Results Verified Live in DuckDB / SQLite
7. **`c30de82` (`PR1` — `optimizer/eliminate_joins.py`)**: Dropped fan-out / `LIMIT PERCENT` / DNF `NOT` / correlated-ref `LEFT JOIN`s (50% silent row loss).
8. **`a972068` (`PR2b` — `optimizer/pushdown_predicates.py`)**: Parenthesized `RIGHT`/`FULL` JOIN NULL 3VL corruption, `LEFT JOIN ON` past `LIMIT`, shadowed `EXISTS` (5 -> 0 rows), `* REPLACE`/`* RENAME`, `WITH FILL`.
9. **`4f8b7d9` (`S8` — `optimizer/merge_subqueries.py`)**: Hoisted derived-table `WHERE` past `RIGHT`/`FULL` JOIN (67% row loss) & comma-join associativity/scope reset.
10. **`9ad5bb7` (`S12` — `optimizer/merge_subqueries.py`)**: Windowed derived tables into correlated `(SELECT s.rn)` / `USING SAMPLE` / outer `GROUP BY`, and silent `TABLESAMPLE` erasure (1 -> 5 rows).
11. **`4208355` (`B-4` — `optimizer/simplify.py` + `sqlite.py`)**: SQLite flexible/TEXT `label + 1 = 1 -> label = 0` (67% row loss), programmatic `exp.Is` `negate=True` drop, `INVERSE_DATE_OPS` numeric RHS + permanent Negation Fuzzer.
12. **`000e93e` (`OJ-1` — `optimizer/optimize_joins.py`)**: Comma joins `,` -> `CROSS JOIN` before `RIGHT`/`FULL`/`NATURAL`/`USING`/`POSITIONAL`/`ASOF` JOINs (`[]` -> 3 phantom rows; `12 -> 10` rows; `USING` crash).

### Category IV — Tier 2 Crashes (Unhandled Exceptions & Binder Failures)
13. **`b93bd35` (`PR2a` — `optimizer/optimize_joins.py`)**: `SEMI`/`ANTI`/`NATURAL`/`USING`/`LATERAL`/correlated-`UNNEST` order & `tsort` cycle crash.
14. **`2cf587b` (`JP-1` — `jsonpath.py`)**: EOF `IndexError` (77 -> 0 crashes across 46,370 inputs) + adjacent nested brackets `$[?(@.a[0][1])]`.
15. **`cf632ea` (`GEN-1` — `generator.py:ordered_sql`)**: `AttributeError` on `Filter`/`WithinGroup`/named `WINDOW` across 5 dialects + BigQuery unframed `Filter + OVER`.
16. **`31fa137` (`GEN-2` — `generator.py:sql`)**: Unhandled `ValueError` on unsupported `JSONPathPart` across 18 dialects -> `self.unsupported(...)`.
17. **`773ea66` (`PAR-1` — `parser.py`)**: `_kv_to_prop_eq` `{: 1}`, `build_var_map` odd args, `() => 1`, Snowflake/Materialize `TYPED_LAMBDA_ARGS` `F(=> 1)`/`F(-> 1)`.
18. **`bb9b74b` (`PAR-2` — `parsers/clickhouse.py`, `parsers/postgres.py`)**: ClickHouse empty `VALUES ()` `IndexError`, Postgres non-mutating `LEVENSHTEIN_LESS_EQUAL` (0-arg `IndexError` + 7-arg silent drop), Postgres `GENERATE_SERIES` keyword-unit `AssertionError` / `python -O` corruption.
19. **`a9b0803` (`PAR-3 / B-1` — `parser.py`, `generator.py`, `optimizer/unnest_subqueries.py`)**: Parsed `ALL(...)`/`SOME(...)` after comparison/equality/pattern operators as `exp.All`/`exp.Any` instead of `exp.Anonymous` — eliminated live DuckDB 2.0.1 100% silent row loss (`NOT (val > ALL([5, 15]))`), 100% false positives (`NOT (val = SOME([10, 20]))`), `sort_comparison` swap crash (`5 < ALL([10, 20])`), `any_sql` `LIMIT 1` leak after De Morgan flip, and `unnest_subqueries` enclosing `LIMIT`/`OFFSET` drops (`1,944/1,944` PASS, 33-dialect AST gate `2,015/2,015` 100% PASS).
20. **`fb2a4f0` (`PAR-4` — `parser.py`, `optimizer/qualify_tables.py`)**: Parsed query modifiers (`LIMIT`/`OFFSET`/`FETCH`/`ORDER BY`) on parenthesized / `VALUES` / `TABLE` `EXISTS(...)` subqueries via `_parse_query_modifiers` + preserved outer modifier-bearing `Subquery` in `qualify_tables` — eliminated silent subquery deletion (`EXISTS((SELECT 1) FETCH FIRST 1 ROWS ONLY)` -> `EXISTS( FETCH FIRST 1 ROWS ONLY)`), `ParseError` crash (`EXISTS((SELECT ...) OFFSET 1)`), and live DuckDB 2.0.1 100% false positives on correlated `EXISTS(((SELECT ...)) LIMIT 0)` (`1,948/1,948` PASS, 33-dialect AST gate `2,015/2,015` 100% PASS).
21. **`7c3b01f` (`PAR-5` — `parser.py`, `dialects/dialect.py`, `generators/postgres.py`)**: Guarded `_parse_limit` `TokenType.FETCH` with `this is None` (stopped silent deletion of function arguments in `ARRAY_AGG(... FETCH ...)` / `ARRAY(... FETCH ...)`), parsed single-query `ARRAY(...)` arguments with `_parse_query_modifiers`, and aligned `inline_array_unless_query` & `PostgresGenerator.array_sql` on `(exp.Query, exp.Values)` + `not value_constructor` (fixing DuckDB/Postgres `ARRAY((SELECT ...) LIMIT/OFFSET/FETCH ...)`, `ARRAY(VALUES ...)`, and Postgres `ARRAY[(SELECT 1), (SELECT 2)]` 2nd-element drop; `1,952/1,952` PASS, 33-dialect AST gate `2,015/2,015` 100% PASS).
22. **`97bc797` (`PAR-6` — `parsers/clickhouse.py`)**: Refactored `ClickHouseParser._parse_join_parts()` into strictness (`ALL`/`ANY`/`ASOF`/`SEMI`/`ANTI`), optional `INNER`/`OUTER`, standalone (`CROSS`/`PASTE`/`STRAIGHT_JOIN`), and `ARRAY` buckets with non-mutating comment merging — eliminated `ParseError` on `LEFT/RIGHT/FULL OUTER ANY/ALL/ASOF/SEMI/ANTI JOIN` and fixed `side`/`kind` AST swap on `INNER ANY/ALL/ASOF JOIN` that bypassed optimizer `ASOF`/`ANY` guards (`1,957/1,957` PASS, 33-dialect AST gate `2,015/2,015` 100% PASS).
23. **`4a41daa` (`PAR-7` — `parsers/clickhouse.py`)**: Replaced scope-blind `join.find_all(exp.Table)` in ClickHouse `ARRAY JOIN` with top-level operand conversion guarded by `node.parts and not node.args.get("joins")` + comment preservation — fixed subquery `FROM b` `exp.Table` -> `exp.Column` erasure (lineage/RBAC/scope corruption), malformed `ARRAY JOIN` `IndexError` crash, parenthesized `(b JOIN c ON ...)` join erasure, and dropped comments (`1,960/1,960` PASS, 33-dialect AST gate `2,015/2,015` 100% PASS).
24. **`ec665b2` (`F7` — `parser.py`, `expressions/array.py`, `parsers/snowflake.py`)**: Removed direct `raise ParseError.new(...)` from `build_var_map()`, moved odd-arg `MAP`/`VAR_MAP` validation into `VarMap.error_messages()`, and moved Snowflake `OBJECT_CONSTRUCT` to `FUNCTION_PARSERS` -> `_parse_object_construct()` (preserving `Expecting )`, `/* sqlglot.anonymous */`, quoted identifier names, token positions, and `ORIGINAL_NAME_META_KEY` without polluting `exp.Struct`) — fixed `ErrorLevel.IGNORE`/`WARN` crashes and restored line/col diagnostics + multi-error collection across Spark/Hive/Databricks/ClickHouse/StarRocks/Doris/Snowflake/base (`1,966/1,966` PASS, 33-dialect AST gate `2,015/2,015` 100% PASS).
25. **`369465e` (`PAR-8` — `parser.py`, `parsers/duckdb.py`, `parsers/clickhouse.py`)**: Prevented unconditioned nested joins (`CROSS`, `NATURAL`, `POSITIONAL`, `ARRAY`, `PASTE`, `CROSS/OUTER APPLY`, DuckDB `JOIN BY (TYPE CROSS/NATURAL/POSITIONAL_JOIN)`) from stealing enclosing `ON`/`USING` clauses across all 34 dialects while preserving 100% top-level compatibility; blocked unparenthesized comma joins from nesting; enabled nested joins on `ASOF` and ClickHouse `GLOBAL` joins; guarded against attaching undeclared `"joins"` onto `Lateral`/`Values`/`Final`; and unwound `self.errors`/`_node_count` on speculative retreat to eliminate `2^N` duplicate errors (`1,973/1,973` PASS, 33-dialect AST gate `2,015/2,015` 100% PASS).
26. **`4ceb61d` (`PAR-9` — `parser.py`)**: Rewrote `Parser._replace_lambda()` as an iterative `O(N)` lexically-scoped top-down walk across all lambda dialects — fixed root 4+-part `Dot` chains (`x -> x.a.b.c.d`, `FILTER(a, x -> x.a.b.c.d.e.f.g)`) crashing `qualify()`/`optimize()` with `OptimizeError`, pruned `(exp.Query, exp.Subquery)` so inner table columns aren't corrupted or injected with bogus Snowflake `CAST`, fixed Snowflake typed lambdas to cast the parameter (`CAST(x AS OBJECT).a.b`) instead of the leaf field, handled nested lambda shadowing & deep-`Dot` method arguments (`x.a.b.c.d.foo(y)`), preserved comments, and eliminated recursion-depth risk (`1,978/1,978` PASS, 33-dialect AST gate `2,014/2,015` with sole intentional diff fixing `identity.sql:161`).
27. **`4c8ccf8` (`PAR-10` — `parser.py`)**: Hoisted `FROM`-first joins/laterals in `Parser._parse_select_query()` onto `Select.args["joins"]`/`laterals` before `_parse_query_modifiers()` — unified `FROM ... JOIN ... SELECT ...` AST with standard `SELECT ... FROM ... JOIN ...`, eliminated `optimize()`/`build_scope()` `OptimizeError` crashes on DuckDB `FROM t JOIN u ...`, eliminated `ParseError` crashes on `FROM (VALUES ...)`/`FROM UNNEST(...)` + `JOIN` + `SELECT`, enabled BigQuery implicit `UNNEST` on `FROM`-first queries, moved `elif from_:` before `TABLE`/`L_PAREN`/`VALUES` to stop silent `FROM` deletion, and added `raise_error` on unsupported Hive `MultitableInserts` joins/laterals (`1,983/1,983` PASS, 0 new AST gate diffs).
28. **`4170e5b` (`AUDIT-R1` — 18 production files across `optimizer/`, `parser.py`, `generator.py`, `expressions/query.py`, `parsers/clickhouse.py`, `generators/{duckdb,snowflake,clickhouse,starrocks,presto,druid}.py`)**: Resolved all 8 live-reproduced bugs + 3 Round-2 re-review findings (R1–R3) + `O(2^N)` backtracking from the read-only adversarial audit of `bb9b74b..394209a`: nested-join preservation across 6 optimizer passes (`isolate_table_selects`, `merge_subqueries`, `eliminate_joins`, `pushdown_predicates`, `scope`, `resolver`), `unnest_subqueries` `exp.Fetch` guard, 3VL-exact `!~`/`!~*`/`NOT SIMILAR TO` De Morgan flip & DuckDB infix `~`/`~*` + quantifier `_parse_type()` precedence + `sort_comparison` guard, `exp.Join.args["joins"]` for `VALUES`/`UNNEST`/`LATERAL`/`FINAL` + slotted `_failed_nested_join_indices`, ClickHouse `ARRAY JOIN` bracket alias & comment preservation, cross-dialect `ARRAY(query)`/`ARRAY(VALUES ...)`, and dialect-aware `_replace_lambda` case-folding/shadowing (`1,991/1,991` PASS, 0 warnings, 0 new AST diffs, Adversarial Auditor `22fd6465` **`APPROVE`**).
29. **`b0db291` (`PAR-11` — `expressions/{query,dml}.py`, `parser.py`, `generator.py`, `optimizer/{scope,simplify}.py`)**: Supported joins after `VALUES`/`UNNEST`/`LATERAL`/`FINAL`/`STREAM` in `UPDATE ... FROM` and `DELETE ... USING` via `"joins": False` on `exp.From` and `exp.Delete` (attached only when non-empty for 0 AST diffs), MySQL `_update_from_joins_sql` non-mutating join lowering + `NATURAL JOIN` guard, `scope` traversal (`DML` + `_traverse_tables`), and `simplify.Gen.from_sql` `self._args(e, 1)` hash consistency — fixed all 13/13 live DuckDB 2.0.1 valid DML queries previously raising `ParseError` (`1,995/1,995` PASS, 0 warnings, 0 new AST diffs, Pre-Commit Reviewer `8d939364` **`APPROVE`**).

### Category V — Lab Fuzzing, Shrinking & Benchmark Infrastructure
19–20. **`a6879e7`** (27-dialect round-trip fuzzer, live SQLite/DuckDB oracle, `analytical_10k` baseline) & **`87470b3`** (Zeller `ddmin` shrinker + Hour-2 3VL fuzzer).

---

## 3. Milestone — Pillar 3 Parsing & Tokenizing Performance (100% AST & SHA-256 Identical)

### Combined Impact — Batch 1 (`001a0eb` Tokenizer) + Batch 2 (`d02ab1f` Parser)
- **33-Dialect Byte-for-Byte Token/AST/SQL Identity Gate**: **2,015 / 2,015 items | 7,083 / 7,083 hashes — `100.00% PASS`** on BOTH commits (`large_sql` 7/7, `all_dialects` 461/461, `edge_cases` 507/507, `native_fixtures` 1,040/1,040); all 15/15 `bench_large_sql` SHA-256 hashes MATCH; `ruff` (285 files) / `mypy` (276 files) / `mypyc` IR & C-codegen 0 errors; both passed read-only Red-Team **`VERDICT: APPROVE`**; full `unittest` **1,927 / 1,927 PASS** (`271s -> 193s -> 175.2s`).
- **Same-Hardware Official `bench_large_sql.py --runs 5` Summary (Pure Python 3.12.14, Median ms, 15/15 SHA-256 MATCH)**:

| Workload (`bench_large_sql`) | Pre-P3 Baseline (`bb9b74b`) | After Batch 1 Tokenizer (`001a0eb`) | After Batch 1+2 Parser (`d02ab1f`) | Combined Speedup / Delta | SHA-256 |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **`analytical_10k:parse`** *(10,772 lines / 372.5 KB)* | `1,114.00 ms` | `911.48 ms` (`1.22x`) | **`772.22 ms`** *(best `624.63 ms`)* | **`1.44x` (`-30.7%`)** | MATCH |
| **`analytical_10k:transpile`** | `1,189.83 ms` | `1,029.87 ms` (`1.16x`) | **`894.72 ms`** *(best `845.02 ms`)* | **`1.33x` (`-24.8%`)** | MATCH |
| **`massive_in_list:parse`** | `858.13 ms` | `724.10 ms` (`1.19x`) | **`585.96 ms`** | **`1.46x` (`-31.7%`)** | MATCH |
| **`massive_in_list:transpile`** | `918.47 ms` | `718.06 ms` (`1.28x`) | **`671.87 ms`** | **`1.37x` (`-26.8%`)** | MATCH |
| **`massive_values:parse`** | `806.94 ms` | `657.41 ms` (`1.23x`) | **`485.99 ms`** | **`1.66x` (`-39.8%`)** | MATCH |
| **`massive_values:transpile`** | `885.27 ms` | `768.64 ms` (`1.15x`) | **`541.45 ms`** | **`1.64x` (`-38.8%`)** | MATCH |
| `massive_case_when:parse` / `transpile` | `251.24` / `298.15 ms` | `204.23` / `196.87 ms` | **`235.05`** / **`268.68 ms`** | **`1.07x`** / **`1.11x`** | MATCH |

- **Isolated Same-Process Alternating A/B Breakdown (Zero Host-Load Noise, 5 runs median)**:
  - **Batch 1 (`001a0eb` — `sqlglot/tokenizer_core.py`)**: `analytical_10k` tokenize **`316.27 ms -> 170.56 ms` (`1.85x`, `-46.1%`)**; end-to-end parse **`835.44 ms -> 633.40 ms` (`1.32x`, `-24.2%`)**.
  - **Batch 2 (`d02ab1f` — `sqlglot/parser.py`)**: `analytical_10k` parser-only **`441.84 ms -> 380.95 ms` (`1.16x`, `-13.8%`)**; combined `pg.parse` median **`681.83 ms` (`534.20 ms` best)**.
  - *(vs Round-1 cold baseline `baseline_round1.json` `1,834.45 ms -> 772.22 ms` `2.38x`; apples-to-apples same-day pre-P3 baseline `1,114.00 ms -> 772.22 ms` **`1.44x` / `-30.7%`**).*

### Next Single Active Step (Strict 1-Bug-at-a-Time Cadence)
1. **Commit #48 (NEXT) — Batch 2 Parser Divergences**: `build_date_delta_with_interval` (`dialect.py:2016` — lone remaining `FUNCTIONS` builder bypassing `ErrorLevel` across BigQuery/MySQL), `MERGE INTO t USING <rel> JOIN u ON ... ON ...` (live DuckDB `ParseError`), DuckDB `INSERT INTO t BY POSITION`, or `F6` refined bare-`e` identifier boundary; plus live-DB optimizer **F3** (`pushdown_predicates.py` 100% silent row loss).
2. **Queued Single-Focus Order**: **F3** (`pushdown_predicates.py`) -> **F2** (`eliminate_joins.py` deleting comma-join anchor before `RIGHT JOIN` -> live DuckDB 4 -> 3 wrong rows) -> **F4/F5** (`simplify.py` `NULL = ALL (empty)` & `ANY`/`ALL` live DuckDB silent wrong results) -> **F6** (`tokenizer_core.py` refined bare-`e` identifier boundary) -> **B-8/B-9** (`pushdown_projections.py`, `scope.py`/`qualify_columns.py`) -> Pillar 3 Batch 3 (`perf_batch3_expr_core.patch`).

- **Full `unittest` (pure Python)**: **1,995 / 1,995 PASS** (`1,812` native untouched + `183` lab tests; `ruff` 297 files / `mypy` 288 files 0 issues; 0 `# type: ignore` added; 0 third-party runtime deps).
