# MEMORY.md — Working State, Workflow Rules & Handoff Knowledge

**Branch**: `ai-lab/sqlglot-hardening` (base `main` `ba06510`, local HEAD `4ceb61d` — **40 commits**, `001a0eb..4ceb61d` pending one-time GCM GitHub re-auth push)
**Last Updated**: 2026-11-29 04:41 +08:00

---

## 1. Operating Model (Subagent Policy 2026-11-29 — Persistent Long-Lived Role Sessions)

- **One long-lived session per role (NO time/milestone rotation)**: Keep reusing each role's active subagent via `send_message`; rotate ONLY on (1) context pressure, (2) two consecutive zero-output rounds, or (3) role track change, and always write a handoff in `MEMORY.md` before rotating.
- **Active Long-Lived Subagents**:
  - `Persistent Pre-Commit Reviewer` (`research`, `Model="inherit"`): `8d939364-c9af-4af4-807c-20db00ee9ff0` (alive, verified `PAR-6`, `PAR-7`, `F7`, `PAR-8`, & `PAR-9` — all sharp & verified; continue monitoring context pressure per 2026-11-29 policy).
- **Resource & Pacing Rules**: Keep **at most 1 heavy process** (full `unittest` / benchmark / 5x fuzz) running at a time; strictly **1 bug / 1 commit per round** with clear design rationale (**为什么这么改**).
- **Pre-commit Gate**: Every commit requires (1) read-only diff review via our persistent reviewer, (2) full `ruff check .`, `ruff format --check .`, `mypy sqlglot tests`, 33-dialect AST gate, and full `python -m unittest` (`$env:OPENBLAS_NUM_THREADS="1"`), (3) `git push github ai-lab/sqlglot-hardening` when credentials allow (never force push, never `--no-verify`, never push to `origin`).
- **Heartbeat**: 15-minute cron (`*/15 * * * *`, `IsDaemon: true`). If nothing actionable on tick, end turn immediately with zero tool calls and zero chat repetition.
- **`HOURLY_BRIEF.md`**: Update ONLY on commits, milestones, or new decisions.

---

## 2. Environment & Iron Code Rules

- **OS / Shell**: Windows, PowerShell 5.1 (**NEVER** use `&&`; chain with `; if ($?) { ... }`; commit via `@'...'@ | git commit -F -`).
- **Python**: `.venv/Scripts/python.exe` (CPython 3.12.14, pure Python mode — no `.pyd`/`.so` `sqlglotc`). Tools: `.venv/Scripts/ruff.exe`, `.venv/Scripts/mypy.exe`, `duckdb` (`2.0.1`), `sqlite3` (`3.53.1`), `pandas`, `pyperf`.
- **Hard Guardrails**:
  - Zero `# type: ignore`, zero `typing.Protocol`, zero Pratt parser, zero third-party runtime deps, zero edits/skips in native tests/fixtures.
  - **Mypyc Safety**: NEVER subclass compiled `Parser`, `Tokenizer`, `Generator`, or `Expr` in `tests/lab/`.
  - **Subclass Cache Safety**: Any precomputed class-level `frozenset`/`dict` added to `Parser` or `Tokenizer` MUST be rebuilt in `__init_subclass__`.
  - **Generator Rules**: Auto-discovered `<expr>_sql` methods (not `TRANSFORMS` lambdas); use `exp.*` / `self.func()` (no SQL f-strings); check `is_string` vs `is_type()`; use `to_py()`.
  - **Upstream Fixture Pins (NEVER Break)**:
    - `optimize_joins.sql:28-29`: `NATURAL JOIN z -> NATURAL JOIN z ON TRUE`
    - `test_snowflake.py:3859-3940`: `@s/a--b`, `@s/a//b`, `@s/a/*b` as `STAGE_PATH`
    - `test_parser.py:1396-1406`: trailing `; -- comment` as `exp.Block`
    - `test_duckdb.py:1218`: `$🦆$foo$🦆$` dollar-quote tag
    - `test_expressions.py:547`: `x >= ALL(:x)` -> `x >= ALL(SELECT 1)`
    - `pushdown_projections.sql:218-219`: BigQuery identity `agg.a AS a` pruned under `GROUP BY a HAVING a >= 1`
    - `pushdown_projections.sql:228-229`: With two window projections (`agg` unused, `rn` used) under `QUALIFY a >= 1`, `agg` still pruned.

---

## 3. Merged & Pushed Commits (20 Total on `github/ai-lab/sqlglot-hardening`, `bb9b74b`)

1. `a6879e7` — Lab harness (27-dialect round-trip fuzzer, SQLite/DuckDB oracle, `analytical_10k` baseline `1,834.5 ms` parse / `2,350.9 ms` transpile, SHA-256 locked).
2. `c30de82` — `optimizer/eliminate_joins.py` fan-out, `LIMIT PERCENT`/`WITH TIES`, unnamed `DISTINCT`, DNF `NOT`, correlated refs.
3. `87470b3` — Zeller `ddmin` shrinker + Hour-2 3VL/cross-dialect fuzzer.
4. `b93bd35` — `optimizer/optimize_joins.py` `SEMI`/`ANTI`/`NATURAL`/`USING`/`LATERAL`/correlated-`UNNEST` order & scope-isolated DAG.
5. `a972068` — `optimizer/pushdown_predicates.py` parenthesized `RIGHT`/`FULL` JOIN 3VL, nested `Subquery` wrappers, scope-isolated `replace_aliases`, `* REPLACE`/`* RENAME`, `WITH FILL`.
6. `83a58e3` — **[SEC-1 / C-1]** `tokenizer_core.py` nested block comment silent full-table `DELETE` + EOF `IndexError`.
7. `f4caa9b` — **[SEC-4 / C-2]** `parser.py` `CONNECT BY` global `ClassVar` mutation -> slotted `_prior_depth` + `try...finally`.
8. `dd1594b` — **[SEC-2 / C-1b]** `tokenizer_core.py` greedy operators stealing comment openers (`#--`, `//*`, `||/*`, `|/*`, `-|--`, `#>`).
9. `ab9909d` — **[G-1]** `dialects/bigquery.py` `COERCES_TO |=` -> `|` + permanent 34-dialect Class-Attribute Immutability Snapshot Fuzzer (177 classes / 1,523 attrs).
10. `698354f` — **[WS-1]** `tokenizer_core.py` scientific notation absorbing unspaced `+`/`-`/`.` across 31 dialects.
11. `b818d1a` — **[SEC-3 / WS-2]** `tokenizer_core.py` validated dollar-quote heredoc tags (`$a+$b` `FROM`/`WHERE` erasure) + 33-dialect comment/whitespace invariance fuzzer.
12. `4f8b7d9` — **[S8]** `optimizer/merge_subqueries.py` `WHERE` hoisting past `RIGHT`/`FULL` JOIN, comma-join associativity/scope reset, `_can_merge_where_into_on` whitelist.
13. `9ad5bb7` — **[S12]** `optimizer/merge_subqueries.py` windowed derived tables & `TABLESAMPLE` erasure.
14. `4208355` — **[B-4]** `optimizer/simplify.py` + `sqlite.py` `SAFE_TO_SIMPLIFY_NUMERIC_EQUALITY = False`, skip `exp.Is` (`negate=True`), guard non-numeric & `INVERSE_DATE_OPS` + permanent Negation Fuzzer.
15. `000e93e` — **[OJ-1]** `optimizer/optimize_joins.py` preserved comma joins before tighter-binding `RIGHT`/`FULL`/`NATURAL`/`USING`/`POSITIONAL`/`ASOF` joins.
16. `2cf587b` — **[JP-1]** `jsonpath.py` EOF `IndexError` (77 -> 0 crashes) + adjacent nested brackets + seeded crash fuzzer.
17. `cf632ea` — **[GEN-1]** `generator.py:ordered_sql` unwrap `Filter`/`WithinGroup` + named `WINDOW` `Identifier` + BigQuery unframed `Filter + OVER`.
18. `31fa137` — **[GEN-2]** `generator.py:sql` cold-path `self.unsupported(...)` for `JSONPathPart`.
19. `773ea66` — **[PAR-1]** `parser.py` `_kv_to_prop_eq`, `build_var_map`, `() => 1`, `TYPED_LAMBDA_ARGS` crashes.
20. `bb9b74b` — **[PAR-2]** `parsers/clickhouse.py` empty `VALUES ()` + `parsers/postgres.py` non-mutating `LEVENSHTEIN_LESS_EQUAL` (0-arg & 7-arg) + `GENERATE_SERIES` keyword-unit step (`1,927/1,927` full `unittest` PASS).
21. `001a0eb` — **[PERF-1]** `tokenizer_core.py` hot-path acceleration (`analytical_10k` tokenize `316.27 -> 170.56 ms` **1.85x**, end-to-end parse `835.44 -> 633.40 ms` **1.32x**; official `bench_large_sql` `1,114.00 -> 911.48 ms` **1.22x**; 33-dialect AST gate `2,015/2,015` 100% PASS; `1,927/1,927` PASS; Red-Team `APPROVE`).
22. `d02ab1f` — **[PERF-2]** `parser.py` precomputed `Parser.__init_subclass__` dispatch sets + inlined expression hot paths (`analytical_10k` parser-only A/B `441.84 -> 380.95 ms` **1.16x**; combined B1+B2 official `bench_large_sql` `1,114.00 -> 772.22 ms` **1.44x, -30.7%**, `massive_values:parse` `806.94 -> 485.99 ms` **1.66x**; 33-dialect AST gate `2,015/2,015` 100% PASS; `1,927/1,927` PASS; Red-Team `APPROVE`).
23. `a85a86b` — **[SEC-5 / F1]** `tokenizer_core.py` shortest-prefix `_nested_comment_starts` in `_CoreTables` fixing `/*+ /* */ OR 1 = 1 -- */` security bypass & `SELECT 1 /*+ /* a */ */ + 2` crash across all hint+nested dialects (`test_regressions_f1_hint_nested_comment.py`, 33-dialect AST gate `2,015/2,015` 100% PASS, `1,934/1,934` PASS, Red-Team `e0ad4a94` `APPROVE`).
24. `cc9f3a5` — `docs(lab)` committed 6 lab docs (`BASELINE.md`, `DECISIONS.md`, `HOURLY_BRIEF.md`, `MEMORY.md`, `ROADMAP.md`, `UPSTREAM_CANDIDATES.md`).
25. `a9b0803` — **[PAR-3 / B-1]** `parser.py` + `generator.py` + `optimizer/unnest_subqueries.py`: parsed `ALL(...)`/`SOME(...)` after `EQUALITY`/`COMPARISON`/active `RANGE_PARSERS` pattern operators into `exp.All`/`exp.Any` instead of `exp.Anonymous` (fixed live DuckDB 2.0.1 100% silent row loss on `NOT (val > ALL([5, 15]))`, 100% false positives on `NOT (val = SOME([10, 20]))`, `sort_comparison` swap crash on `5 < ALL([10, 20])`, and Postgres `SOME(ARRAY[1])` -> ClickHouse/Spark transpilation). Also preserved `tests/test_expressions.py:547`, fixed `any_sql` wrapping of `exp.Values` and modifier-bearing `exp.Subquery`, and fixed `unnest_subqueries.py` (`exp.All` guard + `_has_enclosing_limit_or_offset` before `SetOperation` rebinding and in `decorrelate()`). Verified 10/10 deterministic (`test_regressions_parser_b1_quantifiers.py`), 33-dialect AST gate `2,015/2,015` (`7,083/7,083` hashes 100% PASS), `1,944/1,944` full `unittest` OK.
26. `acf9969` — `docs(lab)` updated `MEMORY.md` and `HOURLY_BRIEF.md` after Commit #25.
27. `fb2a4f0` — **[PAR-4]** `parser.py` + `optimizer/qualify_tables.py` + `tests/lab/test_regressions_parser_par4_exists_modifiers.py`: fixed `EXISTS ((<query>) LIMIT/OFFSET/FETCH/ORDER BY ...)`, `EXISTS (VALUES ... LIMIT/OFFSET ...)`, and `EXISTS (TABLE u LIMIT/OFFSET ...)` (which previously silently deleted `(SELECT 1)` on `FETCH FIRST`, crashed with `ParseError` on `OFFSET 1`, and caused 100% false positives in live DuckDB 2.0.1 on correlated `EXISTS ((SELECT ...) LIMIT 0)`). Also fixed `qualify_tables.py:139` to keep outer modifier-bearing `Subquery` via `not unwrapped.is_wrapper` without breaking `Subquery.unwrap()` for `eliminate_subqueries.py:151`. Verified `ruff`/`mypy` (279 files 0 issues), 33-dialect AST gate `2,015/2,015` (`7,083/7,083` hashes 100% PASS), `1,948/1,948` full `unittest` OK (`202.7s`).
28. `4f09f9c` — `docs(lab)` updated `MEMORY.md` and `HOURLY_BRIEF.md` after Commit #27 (`PAR-4`).
29. `7c3b01f` — **[PAR-5]** `parser.py` + `dialects/dialect.py` + `generators/postgres.py` + `tests/lab/test_regressions_parser_par5_array_fetch.py`: guarded `TokenType.FETCH` in `_parse_limit` with `this is None` (eliminated silent deletion of function args on `ARRAY_AGG(... FETCH FIRST ...)` & `ARRAY(... FETCH FIRST ...)`), probed single-query `ARRAY(...)` arguments with `_parse_query_modifiers` via `_try_parse` before `_parse_function_args` (preserving Doris custom `ARRAY`, `/* sqlglot.anonymous */`, comments, and positions), and aligned `inline_array_unless_query` & `PostgresGenerator.array_sql` with `DorisGenerator.array_sql` (`len == 1 and isinstance(..., (exp.Query, exp.Values)) and not value_constructor`, fixing DuckDB/Postgres `ARRAY(VALUES ...)` and Postgres `ARRAY[(SELECT 1), (SELECT 2)]` silent element drop). Verified `ruff`/`mypy` (280 files 0 issues), 33-dialect AST gate `2,015/2,015` (`7,083/7,083` hashes 100% PASS), `1,952/1,952` full `unittest` OK (`144.9s`).
30. `1613da8` — `docs(lab)` updated `MEMORY.md` and `HOURLY_BRIEF.md` after Commit #29 (`PAR-5`).
31. `97bc797` — **[PAR-6]** `parsers/clickhouse.py` + `tests/lab/test_regressions_parser_par6_clickhouse_joins.py`: refactored `ClickHouseParser._parse_join_parts()` into strictness (`ALL`/`ANY`/`ASOF`/`SEMI`/`ANTI`), optional `INNER`/`OUTER` (`fallback_kind`), standalone (`CROSS`/`PASTE`/`STRAIGHT_JOIN`), and `ARRAY` buckets with `__init_subclass__` cache rebuild and non-mutating `Token` comment merging. Fixed `ParseError` crashes on `LEFT/RIGHT/FULL OUTER ANY/ALL/ASOF/SEMI/ANTI JOIN` and `side`/`kind` AST corruption on `INNER ANY/ALL/ASOF JOIN` & `ANY/ALL/ASOF INNER JOIN` (restoring optimizer `ASOF`/`ANY` guards). Verified `ruff`/`mypy` (281 files 0 issues), 33-dialect AST gate `2,015/2,015` (`7,083/7,083` hashes 100% PASS), `1,957/1,957` full `unittest` OK (`158.6s`), persistent reviewer `8d939364` verified production code clean.
32. `a0ad263` — `docs(lab)` updated `MEMORY.md` (2026-11-29 subagent policy) and `HOURLY_BRIEF.md` after Commit #31 (`PAR-6`).
33. `4a41daa` — **[PAR-7]** `parsers/clickhouse.py` + `tests/lab/test_regressions_parser_par7_clickhouse_array_join.py`: replaced scope-blind `join.find_all(exp.Table)` in ClickHouse `ARRAY JOIN` with top-level operand traversal `(join.this, *join.expressions)` unwrapping only `Bracket`/`Alias`/plain `Subquery`, guarded by `node.parts and not node.args.get("joins")`, and preserving `node.comments`. Fixed silent subquery `exp.Table` -> `exp.Column` corruption (`ARRAY JOIN (SELECT arr FROM b) AS x`, unaliased `[1, (SELECT x FROM b)]`, `arrayMap`, `arr1[(SELECT idx FROM b)]`), malformed empty-`Table` `IndexError`, parenthesized `(b JOIN c ON ...)` join erasure, and dropped trailing comments. Verified `ruff`/`mypy` (282 files 0 issues), 33-dialect AST gate `2,015/2,015` (`7,083/7,083` hashes 100% PASS), `1,960/1,960` full `unittest` OK (`136.3s`), persistent reviewer `8d939364` verified production code clean.
34. `79b9594` — `docs(lab)` updated `MEMORY.md` and `HOURLY_BRIEF.md` after Commit #33 (`PAR-7`).
35. `5e95cf8` — `docs(agents)` recorded 2026-11-29 persistent subagent policy in `AGENTS.md`.
36. `ec665b2` — **[F7]** `parser.py` + `expressions/array.py` + `parsers/snowflake.py` + `tests/lab/test_regressions_parser_f7_var_map.py`: removed direct `raise ParseError.new(...)` from `build_var_map()`, moved odd-arg `MAP`/`VAR_MAP` validation into `VarMap.error_messages()`, and moved Snowflake `OBJECT_CONSTRUCT` to `FUNCTION_PARSERS` -> `_parse_object_construct()` (preserving `Expecting )`, `/* sqlglot.anonymous */`, quoted identifier names, token positions, and `ORIGINAL_NAME_META_KEY` without polluting `exp.Struct`). Verified `ruff`/`mypy` (283 files 0 issues), 33-dialect AST gate `2,015/2,015` (`7,083/7,083` hashes 100% PASS), `1,966/1,966` full `unittest` OK (`160.96s`), persistent reviewer `8d939364` `APPROVE`.
37. `f4a489a` — `docs(lab)` updated `MEMORY.md` and `HOURLY_BRIEF.md` after Commit #36 (`F7`).
38. `369465e` — **[PAR-8]** `parser.py` + `parsers/duckdb.py` + `parsers/clickhouse.py` + `tests/lab/test_regressions_parser_par8_nested_joins.py`: fixed nested join parsing across all 34 dialects by threading lexically-scoped `nested: bool = False` and `unconditioned: bool = False` through `_parse_joins`/`_parse_join` (`CROSS`, `NATURAL`, `POSITIONAL`, `ARRAY`, `PASTE`, `CROSS/OUTER APPLY`, and DuckDB `JOIN BY (TYPE CROSS/NATURAL/POSITIONAL_JOIN)`), stopping unconditioned inner joins from stealing outer `ON`/`USING` while preserving 100% top-level compatibility (MySQL `CROSS JOIN ... ON`, `NATURAL JOIN ... ON TRUE`), blocking unparenthesized comma joins from nesting, enabling nested joins on `ASOF` and ClickHouse `GLOBAL` joins (guarded by `not match_condition` and `"joins" in kwargs["this"].arg_types`), and unwinding `self.errors`/`_node_count` on speculative retreat (preventing `2^N` duplicate errors). Verified `ruff`/`mypy` (284 files 0 issues), 33-dialect AST gate `2,015/2,015` (`7,083/7,083` hashes 100% PASS), `1,973/1,973` full `unittest` OK (`164.05s`), persistent reviewer `8d939364` `APPROVE`.
39. `09051d4` — `docs(lab)` updated `MEMORY.md` and `HOURLY_BRIEF.md` after Commit #38 (`PAR-8`).
40. `4ceb61d` — **[PAR-9]** `parser.py` + `tests/lab/test_regressions_parser_par9_lambda_scope.py`: rewrote `Parser._replace_lambda()` as an iterative `O(N)` top-down stack walk across all lambda-supporting dialects (Spark, Databricks, DuckDB, Snowflake, Presto, Trino, ClickHouse, Hive): (1) fixed root 4+-part `Dot` chains (`x -> x.a.b.c.d`, `FILTER(a, x -> x.a.b.c.d.e.f.g)`) updating `node` when `parent is None` (previously left `Column(catalog=x, db=a, table=b, this=c)` and crashed `qualify()`/`optimize()` with `OptimizeError`), (2) pruned `(exp.Query, exp.Subquery)` so subquery columns and `Subquery.order` are never corrupted or injected with bogus Snowflake `CAST`, (3) cast `copied[0]` (the parameter itself, `CAST(x AS OBJECT).a.b`) instead of the entire leaf `Dot` chain for Snowflake typed lambdas, (4) handled nested lambda parameter shadowing & deep-`Dot` method arguments (`x.a.b.c.d.foo(y)`), and (5) preserved comments and guarded empty/malformed inputs & deep AST recursion. Verified `ruff`/`mypy` (285 files 0 issues), 33-dialect AST gate `2,014/2,015` (`7,082/7,083` hashes; sole diff = `native_fixtures:identity:0160` `FILTER(a, x -> x.a.b.c.d.e.f.g)` whose SQL hash stayed identical while fixing buggy `Column(x.a.b.c)` -> `Dot`), `1,978/1,978` full `unittest` OK (`192.37s`), persistent reviewer `8d939364` `APPROVE`.

### Review Conclusions & Constraints Archived (Never Lose in Subagent Transcripts!)
- **PAR-9 Review (`8d939364`, persistent reviewer kept alive — `APPROVE`, 0 blocking)**:
  - Verified all 5 fixes + 596 targeted tests clean (`exp.Subquery` vs `exp.Paren` separation, Snowflake `CAST(x AS OBJECT).a.b`/`x:a`/`x.a[0].b`/`x[0]`, nested shadowing, non-matching prefixes `a.x`, malformed `Dot`s, 1,200-deep `+`/`.a` chains).
  - Non-blocking note logged: if a Postgres-derived dialect ever enables `TYPED_LAMBDA_ARGS = True`, `to if isinstance(to := e.args.get("to"), exp.DataType) else False` tightens the `lambda_types` mypyc invariant against `PseudoType`/`ObjectIdentifier`.
- **Prefix `~` Bitwise-NOT Precedence Investigation (Deferred — Documented Blocker)**:
  - Verified via DuckDB 2.0.1 `EXPLAIN (FORMAT JSON)` on non-constant columns: DuckDB's `libpg_query` Bison grammar has a non-monotonic shift-reduce quirk for prefix `~`: `~x + y -> ~(x + y)`, `x + ~y + z -> x + ~(y + z)`, **but** `~x + ~y -> (~x) + (~y)` AND `x + ~y * ~z -> (x + ~y) * ~z` (breaking standard `*` > `+` precedence!). Replicating that in recursive descent (remember `AGENTS.md`: no Pratt parser) without breaking normal arithmetic precedence or creating a DuckDB-only special-case tangle is a poor trade-off; documented clearly rather than forcing a fragile hack. (Note: generator-side parenthesization `(~1) + 2` for `BITNOT(1) + 2` -> DuckDB/Postgres remains a clean standalone generator candidate!)
- **PAR-8 Review (`8d939364`, persistent reviewer kept alive — `APPROVE`)**:
  - Caught & fixed in `369465e`: (1) `"joins" in kwargs["this"].arg_types` guard so `Lateral`, `Values`, and ClickHouse `Final` never receive undeclared `"joins"` (which caused silent deletion of `CROSS JOIN c` on `LATERAL`/`FINAL` and invalid `(VALUES ...) CROSS JOIN c AS b(x)`), (2) unwinding `del self.errors[error_count:]` & `self._node_count = node_count` on speculative retreat in `_parse_join` to eliminate `2^N` duplicate errors on chained bare joins, and (3) decoding DuckDB `JOIN BY (TYPE CROSS_JOIN/POSITIONAL_JOIN/NATURAL_JOIN)` before calling `super()._parse_join(..., unconditioned=...)`.
  - **Follow-up parser/generator candidates discovered during PAR-8 exploration (logged for future rounds)**:
    1. DuckDB `FROM (VALUES (1)) a(x) JOIN (VALUES (1)) b(x) USING (x) SELECT a.x` raises `ParseError` (valid DuckDB `FROM`-first syntax with `VALUES` + `USING`).
    2. Prefix `~` bitwise-NOT precedence divergence: DuckDB/Postgres evaluate `~1 + 2 = ~(1 + 2) = -4` & `~1 * 2 = ~(1 * 2) = -3`, whereas SQLite/MySQL/Spark/SQLGlot parse `(~1) + 2 = 0` & `(~1) * 2 = -4` (silent wrong results on DuckDB/Postgres -> SQLite/Spark/BigQuery/MySQL transpilation!).
    3. `build_date_delta_with_interval` (`sqlglot/dialects/dialect.py:2016`): lone remaining `FUNCTIONS` builder raising `ParseError` directly (bypassing `ErrorLevel` & line/col diagnostics).
    4. `Lateral` / `Values` / `Final` AST + generator support for nested `joins` (currently excluded safely by `"joins" in arg_types`; adding `"joins"` requires auditing `lateral_sql`, `values_sql`, `final_sql`, BigQuery `values_to_unnest`, ClickHouse `values_sql`, and `scope.py`).
    5. ~~`_replace_lambda` (`sqlglot/parser.py:10828-10856`)~~ -> **FIXED in `4ceb61d` (`PAR-9`)!**
- **F7 Review (`8d939364`, persistent reviewer kept alive — `APPROVE`)**:
  - Caught & fixed in `ec665b2`: (1) moving `OBJECT_CONSTRUCT` to `FUNCTION_PARSERS` needed explicit `if self._curr.token_type != TokenType.R_PAREN: self.raise_error("Expecting )")` (since `_parse_function_call` uses `_match` not `_match_r_paren` for `FUNCTION_PARSERS`), (2) explicit `/* sqlglot.anonymous */` check before odd-arg validation (matching `sqlite.py:_parse_iif`), and (3) removing trailing `.` from error messages because `raise_error()` already appends `. Line ..., Col: ...` (prevented `got 3.. Line 1, Col: ...`).
  - **Sibling `ParseError` audit logged for future round**: `build_date_delta_with_interval` (`sqlglot/dialects/dialect.py:2016`) is the only remaining `FUNCTIONS` builder directly raising `ParseError` (bypassing `ErrorLevel` and line/col diagnostics). `OBJECT_CONSTRUCT_KEEP_NULL` already routes through `_parse_json_object` -> `exp.JSONKeyValue` and honors `ErrorLevel`.
- **PAR-7 Review (`8d939364`, persistent reviewer kept alive)**:
  - Caught & fixed in `4a41daa`: empty `Table.parts` `IndexError` on malformed `ARRAY JOIN` under `IGNORE`/`WARN`, `Table.to_column()` dropping `node.comments`, and `ARRAY JOIN (b JOIN c ON b.id = c.id)` losing `Table.args["joins"]`.
- **PAR-6 Review (`8d939364`, persistent reviewer kept alive)**:
  - Caught & fixed in `97bc797`: separating `_STANDALONE_JOIN_KINDS` (`CROSS`/`PASTE`/`STRAIGHT_JOIN`) and `ARRAY` from `_STRICTNESS_JOIN_KINDS` so invalid `INNER CROSS`/`LEFT PASTE`/`RIGHT ARRAY`/`LEFT OUTER ARRAY`/`ARRAY LEFT`/`LEFT STRAIGHT_JOIN` raise `ParseError`; non-mutating `Token` copy to preserve comments on dropped `OUTER`/`INNER` tokens in `start` order without polluting `self._retreat(index)`.
- **PAR-5 Review (`09d94e78`)**:
  - Verified all 34 dialects, `_parse_limit` callers (`L8325`/`L9126`), `ARRAY(...)` probe, `inline_array_unless_query`, `PostgresGenerator.array_sql`, and Doris/BigQuery/Redshift compatibility clean; flagged unused `seq_get` import in `postgres.py:44`, `ruff format` line in `parser.py:8085`, and `ErrorLevel.IGNORE` assertion scope in test (all fixed & verified).
- **PAR-4 Reviews (`9de0f337`, `9b760da6`)**:
  - Caught & fixed in `fb2a4f0`: `/* c2 */` comment on outer `(` (`open_paren_comments = self._prev_comments`), `ErrorLevel.IMMEDIATE` speculative backtracking crash on `EXISTS((case) -> 1)` / `EXISTS((x, from) -> ...)` (fixed with `self._try_parse(...)`), doubly/triply-parenthesized `EXISTS (((SELECT ...)) LIMIT 0)` losing `LIMIT 0` in `qualify_tables.py` (`not unwrapped.is_wrapper`), `update_positions(token)` / `/* sqlglot.anonymous */` / `not anonymous` parity, and `mypy` `[no-redef]` (`node: exp.Expr`).
  - **Pre-existing non-blocking notes logged for future rounds**:
    1. `sqlglot/executor/planner.py`: `execute("SELECT ... WHERE EXISTS ((SELECT 1) LIMIT 0)")` ignores `limit`/`offset` attached to `exp.Subquery` inside `exp.Exists` (only honors `limit` directly on `Select`/`Values`).
    2. `EXISTS(values, x -> x > 1)` in Spark/Trino/Databricks/MySQL is parsed as `Values` (same pre-existing `_parse_select_or_expression` behavior as `FILTER(values, ...)` / `ARRAY_ANY(values, ...)`).
    3. ~~`SELECT ARRAY((SELECT val FROM t) OFFSET 1)` & `_parse_limit` `FETCH`~~ -> **FIXED in `7c3b01f`!**
- **B-1 Reviews (`7239722c`, `9fbdb4ed`, `d103d285`)**:
  - Caught & fixed in `a9b0803`: `any_sql` leaking `LIMIT 1` out of `ANY((SELECT ...) LIMIT 1)` / `ANY((VALUES ...) LIMIT 1)`, `unnest_subqueries` rewriting `ALL((SELECT 10) LIMIT 1)` into invalid scalar `ALL ("_u_0"."10")`, `SetOperation` rebinding bypassing enclosing `LIMIT`/`OFFSET` guard in `unnest()`, missing enclosing `LIMIT`/`OFFSET` guard in `decorrelate()`, nested comment-order reversal during `Subquery` unwrapping, and flaky `UNION ... OFFSET 1` without `ORDER BY` in test.
  - **Pre-existing non-blocking notes logged for future rounds**:
    1. `unnest_subqueries.py:161` `find_in_scope(select, exp.Limit, exp.Offset)` omits `exp.Fetch` for direct `SELECT ... FETCH FIRST ... ROWS ONLY` inside `IN`/`SOME`.
    2. ~~`EXISTS ((SELECT ... WHERE b.id = a.id) LIMIT 0)`~~ -> **FIXED in PAR-4 (Commit #27)!**
- **F6 Tokenizer Constraint (Pinned Upstream Fixtures)**:
  - `tests/test_anonymize.py:461-465` + `sqlglot/anonymize.py:228-235` explicitly pin `1e` and `1.e` (followed by `,`/space/EOF) as `TokenType.NUMBER`, and `test_regressions_dialect_builder_crashes.py:161` pins `GENERATE_SERIES(1, 10, '1e')`.
  - Therefore `F6` MUST reject bare `e`/`E` ONLY when followed by an identifier continuation char (`next == "_" or next.isidentifier()`, e.g., `1ELSE`, `1END`, `1EXCEPT`), NOT when followed by `,`/space/EOF/`+`/`-`!

### Pre-Commit Review & Patch Status Saved (Strict 1-Item-at-a-Time Cadence!)
- **Next Active Single Item — Commit #42**: Top clean Batch 2 parser candidates queued: (1) DuckDB `FROM (VALUES ...) JOIN ... USING/ON ... SELECT` `ParseError`, (2) `build_date_delta_with_interval` (`dialect.py:2016` — lone remaining `FUNCTIONS` builder bypassing `ErrorLevel` & dropping line/col), or (3) `F6` refined bare-`e` identifier boundary; plus live-DB optimizer **F3** (`pushdown_predicates.py` 100% silent row loss). (Prefix `~` parser deferred due to DuckDB `libpg_query` Bison quirk `x + ~y * ~z -> (x + ~y) * ~z`; generator-side `(~1) + 2` parenthesization remains a clean generator candidate.)
- **Subagent Policy (2026-11-29)**: Per updated `AGENTS.md` / `D:\oss-labs\SUBAGENT_POLICY.md`, maintain one long-lived session per role (no time-based rotation; rotate only on context pressure, two consecutive zero-output rounds, or role track change, writing handoff in `MEMORY.md` before rotating).
- **Batch 3 (`sqlglot/expressions/core.py`, `scratch/perf_batch3_expr_core.patch`)**: Ready on disk (`410/410` unit tests, `mypyc` C-codegen 0 errors, `20/20` deep AST SHA-256 match); queued after correctness fixes.
- **Pre-Commit Review Pacing Rule**: Use fast single-pass read-only reviewer (`research`, 1–4 min) instead of 35-min multi-layer pipelines, and strictly execute ONE commit/bug at a time!

---

## 4. Handoff Progress Archived From Retired Subagents

### A. 7 Live-Verified Red-Team Audit Findings (All Reproduced Live on DuckDB 2.0.1 / SQLGlot, 0 `# type: ignore` Added)
1. **[CRITICAL / SECURITY — F1]** `sqlglot/tokenizer_core.py:1084` (`_scan_comment`): In dialects with `NESTED_COMMENTS=True` + `HINT_START="/*+"` (`""`, `databricks`, `spark`, `spark2`, `hive`), `comment_start == "/*+"` only nests on `"/*+"` and ignores nested `"/*"`:
   - `DELETE FROM users WHERE id = 1 /*+ /* */ OR 1 = 1 -- */` (`databricks`) parses with 0 errors as `DELETE FROM users WHERE id = 1 OR 1 = 1`!
   - `SELECT 1 /*+ /* a */ */ + 2` crashes with `ParseError`.
   - Fix: when `nested_comments` and `comment_start == self.hint_start` and `self.comments.get("/*") == comment_end`, match nested openers with `nested_start = "/*"` (len 2).
2. **[CRITICAL / TIER 1 — F2]** `sqlglot/optimizer/eliminate_joins.py:105-115` (`_should_eliminate_join`): Deletes unreferenced single-row comma-join anchor `(SELECT 1 AS k) AS q` before `RIGHT JOIN c` (`SELECT a.id, c.id AS c_id FROM a, (SELECT 1 AS k) AS q RIGHT JOIN c ON c.id = 10`), reparenting `RIGHT JOIN c` onto `a` -> live DuckDB: 4 rows -> 3 wrong rows (empty `a`: `[]` -> 2 phantom rows).
   - Fix: refuse to eliminate a comma join if the immediately following join is a non-comma join.
3. **[CRITICAL / TIER 1 — F3]** `sqlglot/optimizer/pushdown_predicates.py:81-127, 426-438`:
   - `SELECT a.aid, a.x, b.y, c.z FROM a, b NATURAL JOIN c WHERE b.y = 10` rewrites `, b` to `JOIN b ON b.y = 10` before `NATURAL JOIN c` -> live DuckDB: `[(1,100,10,1000),(2,200,10,1000)]` -> **`[]` (100% silent row loss)** (or `Ambiguous reference to column name "id"` crash when `a` and `b` share `id`).
   - Also pushes cross-comma predicates into `JOIN d ON ...` across comma-join boundary (invalid on Postgres).
   - Fix: track `source_groups` incremented on each comma join + block pushing predicates onto a comma join's `ON` clause when it has a tighter-binding follower join.
4. **[HIGH / TIER 1 NULL 3VL — F4]** `sqlglot/optimizer/simplify.py:679, 1369-1370` (`_simplify_binary`):
   - Folds `CASE WHEN NULL = ALL (SELECT 1 WHERE FALSE) THEN 1 ELSE 0 END` (and `NOT (NULL = ANY (empty))`) to `0` instead of `1` in full `optimize()` (live DuckDB: `[(1,)]` -> `[(0,)]`).
   - Also checks `isinstance(expression.parent, exp.If)` without `expression.arg_key == "this"` and omits `exp.DPipe`/`exp.Operator` from `NULL_OK`, folding Oracle `THEN 'a' || NULL` to `NULL`.
5. **[HIGH / TIER 1 NULL 3VL — F5]** `sqlglot/optimizer/simplify.py:1012-1093` (`_simplify_comparison`):
   - `1 < ANY (SELECT t.a FROM t) AND 5 < ANY (SELECT t.a FROM t)` drops `5 < ANY(...)` (live DuckDB: `[]` -> `[(1,)]`).
   - `1 < ALL (SELECT t.a FROM t) OR 5 < ALL (SELECT t.a FROM t)` drops `1 < ALL(...)` (live DuckDB: `[(1,)]` -> `[]`).
   - Fix: bail out when `lr` or `rr` is `exp.SubqueryPredicate` and require left-hand alignment (`ll == rl`).
6. **[MEDIUM-HIGH — F6]** `sqlglot/tokenizer_core.py:1174-1184` (`_scan_number`): Consumes bare `e`/`E` without following digits (`SELECT CASE WHEN 1=1 THEN 1ELSE 2 END`, `1END`, `1EXCEPT` — all `[(1,)]` in live DuckDB, `ParseError` in SQLGlot). Note: update 3 assertions in `test_regressions_ws1.py` if changed.
7. ~~**[MEDIUM — F7]**~~ **FIXED in `ec665b2`**: `sqlglot/parser.py` (`build_var_map`), `sqlglot/expressions/array.py` (`VarMap.error_messages`), and `sqlglot/parsers/snowflake.py` (`_parse_object_construct`). Sibling logged: `build_date_delta_with_interval` (`sqlglot/dialects/dialect.py:2016`).

### B. Pre-Audited Tier 2 Optimizer Blueprints (`B-8` & `B-9`)
- **`B-8` (`sqlglot/optimizer/pushdown_projections.py`)**: Keep non-identity alias refs in `("qualify", "having", "group", "windows")` via `find_all_in_scope`, and preserve sole window under `QUALIFY` via `qualify_windows` bitmask fixpoint (preserves `pushdown_projections.sql:218-219, 228-229`).
- **`B-9` (`sqlglot/optimizer/scope.py` & `sqlglot/optimizer/qualify_columns.py`)**: Track `self_referenced` correlated child sources in `external_columns`, filter `local_columns` in `source_columns`, and guard `external_column_ids` + `LATERAL` in `_qualify_columns` (fixes `UNNEST(u.arr) AS u(v)` and `LATERAL (SELECT u.arr AS v) AS u` `OptimizeError`/`BinderException`).
- **ClickHouse follow-up**: `sqlglot/dialects/clickhouse.py:66,83` `generate_values_aliases()` indexes `values[0]` on empty `VALUES ()`.

### C. Current Priority Sequence (Checkpoint 17 — Approved Pillar 3 Order: Tokenizer -> Parser -> Expr Core)
1. **DONE — 5x Fresh-Seed Look-Back Mega-Fuzz**: All 5 fuzzers 100% CLEAN (`36,210` cases/ops, `0` failures, logged in `HOURLY_BRIEF.md`).
2. **ACTIVE — Pillar 3 Parsing & Tokenizing Performance** (same-hardware baseline `perf_baseline_pre_p3.json`: `analytical_10k:parse` = `1,114.00 ms` median / `transpile` = `1,189.83 ms`, 15/15 SHA-256 MATCH vs `baseline_round1.json`).
   - **Approved Order**: **Batch 1 `tokenizer_core.py` (39.7%) -> Batch 2 `parser.py` (47.4%) -> Batch 3 `expressions/core.py` (12.6%)**.
   - **Mandatory Gates Per Commit**: 33-dialect byte-for-byte Token/AST/SQL identity gate (`scratch/ast_identity_gate.py`), same-hardware before/after benchmark numbers (revert ineffective tweaks!), full `ruff`/`mypy`/`unittest`, fresh read-only `DeepInvestigator` `APPROVE`, immediate `git push github ai-lab/sqlglot-hardening`, and `HOURLY_BRIEF.md` update.
   - **DeepInvestigator Verified Correctness Traps (`b459554f`)**:
     - *Tokenizer*: `_var_re.match` can return `None` on Unicode `\u00a0`; exclude `SEMICOLON`/quotes/format_strings/comments/identifiers/commands/keyword_trie from `_pure_single_tokens`; **ALWAYS update `self._prev_token_line = self._line`** on every inlined `Token` append; check `U+0131`/`U+017F` non-ASCII `.upper()`; preserve `\r`/`\r\n` line counts in `_scan_comment` (MySQL); guard `if self._comments:` at L1122 before `_prev_has_comments = True`; maintain `_prev_has_comments` at all 5 sites incl. command truncation L931; NEVER alias empty `Token.comments` `[]` (`parser.py:9350` mutates in place!).
     - *Parser*: rebuild ALL new `ClassVar` caches in `Parser.__init_subclass__`; `_NO_PAREN_FIRST_CHARS` needs BOTH upper & lower + `text[0] > "\x7f"`, check `self._prior_depth` OUTSIDE `_NO_PAREN_FIRST_CHARS` (`SEC-4`); clear `self._prev_comments = []` on 1-part commented fast path; `_ALIAS_START_TOKENS` MUST include `*cls.PLACEHOLDER_PARSERS`; keep calling `self._parse_factor_operand()` for `SQLiteParser` and `self._parse_type()` for `TeradataParser`/`MySQLParser`; guard `_parse_at_time_zone` with `_AT_TEXTS`; NEVER pass `negate=False` in `_build_predicate`.
     - *Expressions*: `Expr.__init__` inline `_set_parent` (safe with `TimeUnit` & `DateTrunc`, 0 `list` subclasses); `update_positions` 4-key `_meta` literal when `self._meta is None`; `Expression.copy()`/`__deepcopy__()` direct parent wiring + `comments.copy()`.
