# DECISIONS.md — Architecture & Evolution Decisions Log

This file records all human guidance, priority calls, and architectural decisions made during the SQLGlot Deep Refactoring & Evolution Lab.

## Initial Mandate (Round 0 — 2026-11-27)

- **Branch isolation**: All work lives strictly on `ai-lab/sqlglot-hardening` branched from `main` (`ba06510`). Never modify `main`/`master`.
- **Zero third-party runtime dependencies**: Core `sqlglot/` remains 100% pure Python stdlib with optional `sqlglotc` mypyc compatibility preserved.
- **100% backwards compatibility**: Preserve existing dialect SQL formatting and public AST node conventions; never weaken or skip existing tests; never cheat with `# type: ignore` or `Any`.
- **4-Agent Resident Architecture**:
  - Director (Main Thread): Orchestration, archaeology, PR slicing, full regression verification, sole `git commit` authority, lab docs.
  - Slot 1 (`sql-compiler-agent`): Exclusive write ownership of `sqlglot/` core source.
  - Slot 2 (`sql-fuzz-bench-agent`): Exclusive write ownership of `tests/lab/` and `benchmarks/lab/`.
  - Slot 3 (`reviewer-agent`): Strictly read-only red-team auditor & pre-commit gatekeeper (`APPROVE` / `REQUEST_CHANGES`).
- **Four Evolution Pillars**:
  1. 25+ SQL dialect round-trip & cross-dialect differential fuzzing (`parse -> generate -> parse` AST equivalence + pre/post-optimize execution equivalence on `sqlglot.executor` & `sqlite3`/`duckdb`).
  2. SQL Optimizer pass deepening & semantic mine-sweeping (`optimizer/`).
  3. Lexer/Parser hot-path performance profiling & >= 15% verified speedup on large SQL scripts with byte-for-byte identical output.
  4. Strict static typing (`mypy`) & modern SQL edge-syntax coverage for DuckDB / ClickHouse / Postgres / MySQL.
- **Session Permission Mode**: Switched to `always-proceed` autonomous mode at 12:13+08:00; continue autonomously with 5-minute daemon heartbeat and hourly briefs (`HOURLY_BRIEF.md`).

---

## Human Checkpoint Decisions

### Checkpoint 1 (2026-11-27 13:09 +08:00) — Resource Guardrails & Hour 2 Focus

#### Operational / Resource Constraints (MANDATORY, ENTIRE SESSION)
1. **Strict Concurrency Cap**: Host is running 10 concurrent projects (~93% committed RAM, 100% CPU). Limit all test/build workers to `<= 2` (never launch parallel `unittest`/`mypy`/`benchmark` jobs). Only one `ruff`/`mypy` invocation at a time.
2. **Single Heavy Task Gate**: At most **1 heavy task** (full `unittest`, heavy benchmark, build) may run at any moment across this repo. Subagents MUST NOT run full `python -m unittest` or heavy multi-run benchmarks independently — run only targeted unit tests / small-scale benchmark params, and queue with Director for full-suite regression runs.
3. **Zero Idle Daemons / Lean Benchmarks**: No dev servers, watch modes, or browsers. Run benchmarks with small/lean iteration & size parameters first to keep RAM/CPU low.

#### Technical & Evolution Direction (Hour 2)
1. **Zero Deps & Dialect Compatibility Iron Rule**: Strictly preserve zero third-party runtime dependencies and 100% existing dialect formatting / AST compatibility. Do NOT alter existing native test assertions (`test_dialect.py` S3 / ClickHouse `<> ANY` remain flagged for explicit decision).
2. **Fuzzer Firepower Focus**: Double down on **(a) Nested CTE + Window Functions + OUTER JOIN predicate pushdown + NULL three-valued logic (3VL)** and **(b) Postgres / MySQL / DuckDB / ClickHouse cross-dialect transpilation edges**.
3. **Evidence-Based Performance Gate**: Every hot-path performance optimization MUST include same-hardware before/after measured timings (with byte-for-byte SHA-256 output equivalence); immediately revert/roll back any ineffective micro-tweak.

### Checkpoint 2 (2026-11-27 13:48 +08:00) — Anti-Bullshit Spot-Check & Hardening Freeze
1. **Pause New Dialect Features**: Temporarily freeze new dialect feature work until the spot-check red-team audit completes.
2. **Mandatory >= 3 Real Risks Gate**: `reviewer-agent` must audit all current branch diffs (`eliminate_joins.py`, `optimize_joins.py`, `pushdown_predicates.py`, `tests/lab/`, `benchmarks/lab/`) specifically for NULL 3VL corruption, `LEFT JOIN` predicate pushdown errors, dialect quoting/escaping/case-sensitivity regressions, and `# type: ignore` bypasses, identifying >= 3 concrete line-referenced risks.
3. **Fix -> Test -> Red-Team APPROVE**: Add reproducer tests (including `sqlite3` equivalence checks) for every identified risk, fix them completely, pass full red-team `APPROVE`, and report back before resuming new features.

### Checkpoint 3 (2026-11-27 16:21 +08:00) — Director Steering: Upstream-Grade Semantic Commits First + Delta-Debugging Minimizer
1. **Converge & Merge PR #1 & PR #2 Immediately**: Freeze scope expansion on PR #1 (`eliminate_joins.py`) and the 6 Spot-Check fixes (`optimize_joins.py`, `pushdown_predicates.py`); finish red-team `APPROVE`, run full regression, and commit cleanly without adding scope.
2. **Semantic Correctness First (1 Bug = 1 Upstream-Quality Commit)**: Prioritize P0 SQL semantic correctness bugs (`optimize_joins`, `pushdown_predicates`, `merge_subqueries`, `unnest_subqueries`, `eliminate_subqueries`, `canonicalize`, etc.) over performance. Every semantic fix gets its own independent commit whose commit message includes a crisp **`Wrong SQL -> Correct SQL`** minimal reproducer (upstream-PR quality).
3. **Add Delta-Debugging (`ddmin`) Automatic SQL Shrinker**: Build a general AST/SQL delta-debugging minimizer in `tests/lab/` and wire it into the fuzzers/oracles so every discovered failure is shrunk to the shortest possible SQL reproducer (making regression tests and red-team reviews faster and clearer).
4. **Defer 15% Tokenizer/Parser Perf PR**: Hold the Tokenizer/Parser/Generator performance PR until all P0 semantic bugs are fixed and merged.
5. **All-Out Depth Within Memory Cap**: Go deep on line-by-line red-team reviews, archaeology, design comparisons, test design, and fuzz rounds (no skimping on depth). Keep the **sole hard host guardrail**: **at most 1 heavy process (full test suite / build / benchmark) at a time, concurrency <= 2**.

### Checkpoint 4 (2026-11-27 16:51 +08:00) — Unleash `ddmin` Fuzzing, 3-Bucket Triage & `UPSTREAM_CANDIDATES.md`
1. **Split & Merge PR #2 Immediately**: Commit `optimize_joins.py` (Commit #4) and `pushdown_predicates.py` + `tests/lab/test_regressions_pr2.py` (Commit #5) as two independent commits with `"Wrong SQL -> Correct SQL"` + live DuckDB/SQLite evidence.
2. **Unleash Multi-Seed, Multi-Dialect `ddmin` Fuzzing**: Run `ddmin`-backed fuzzing across multiple seeds, richer dialect combinations, and longer durations (single-threaded / concurrency <= 2), shrinking every discovered failure to minimal SQL and triaging into 3 buckets: **(A) Dialect Transpilation**, **(B) Optimizer Semantic**, **(C) Parser Crash**.
3. **1 Bug = 1 Upstream Commit**: Fix the most severe bug in each bucket one at a time, with `"Wrong SQL -> Correct SQL"` and live DuckDB/SQLite mismatch evidence in every commit message.
4. **Maintain `UPSTREAM_CANDIDATES.md`**: Track every clean, minimal-reproducer, upstream-PR-ready fix in root `UPSTREAM_CANDIDATES.md` (problem, minimal reproducer, DuckDB/SQLite evidence, root cause/fix, commit SHA).
5. **Refresh `HOURLY_BRIEF.md` & Keep Perf Deferred**: Immediately update stale `HOURLY_BRIEF.md`; keep Tokenizer/Parser performance PR deferred behind semantic correctness; go all-out on red-team review and fuzzing depth.

### Checkpoint 5 (2026-11-27 17:21 +08:00) — EMERGENCY TOP PRIORITY: C-1 Nested Comment Data-Loss & C-2 `CONNECT BY` Global State Poisoning
1. **Pause `merge_subqueries` Temporarily**: Hold `merge_subqueries.py` rework until C-1 and C-2 are completely fixed, reviewed, tested, and merged (then return to `merge_subqueries` and optimizer queue).
2. **Immediate Priority #1 — C-1 (`tokenizer_core.py` nested block comments)**: Silent `WHERE`-clause deletion (`DELETE FROM users /* /* a */*/ WHERE id = 42 /*/* b */ */ /*/* c */ */` -> `DELETE FROM users`) is a production data-destruction hazard. Fix as standalone Commit #6 and place at the **VERY TOP of `UPSTREAM_CANDIDATES.md`** marked `[CRITICAL / HIGHEST PRIORITY]`.
3. **Immediate Priority #2 — C-2 (`parser.py` `CONNECT BY` global `ClassVar` mutation)**: One syntax error permanently poisons `Parser.NO_PAREN_FUNCTION_PARSERS["PRIOR"]` for the entire process (plus `KeyError: 'PRIOR'` on valid nested `CONNECT BY`). Fix as standalone Commit #7 and place at the **VERY TOP of `UPSTREAM_CANDIDATES.md`** marked `[CRITICAL / HIGHEST PRIORITY]`.
4. **Wide-Range Comment & Whitespace Semantic Invariance Fuzzer**: Build `tests/lab/test_comment_invariance_fuzzer.py` injecting arbitrary single-line, block, nested-block, and adversarial-character comments + whitespace between random tokens of valid SQL across dialects, asserting AST (comments/positions stripped) is 100% invariant ("comments must never alter semantics").
5. **Codebase-Wide Global Mutable State Audit**: Have `reviewer-agent` sweep all of `sqlglot/` for any other parse/tokenize/generate/optimize code mutating class-level dicts/lists/sets, module globals, or caches.

### Checkpoint 6 (2026-11-27 17:51 +08:00) — Hourly Architect Inspection Sync
- Reaffirmed core guardrails: **zero external runtime dependencies**, **100% original dialect format & native test compatibility**, **single heavy task / concurrency <= 2** host memory cap, and **same-hardware before/after timing gate** (with immediate rollback of ineffective tweaks) once performance work resumes after semantic bugs.
- Immediate sequence: finish **C-1** (`tokenizer_core.py` nested comments) → **C-2** (`parser.py` `CONNECT BY` `ClassVar`) → newly discovered **G-1** (`bigquery.py` `COERCES_TO` global mutation) & **Comment Invariance Fuzzer** findings → resume `merge_subqueries.py` (BUG-1/S8) & 31-bug `ddmin` queue (focusing on Nested CTE + Window + OUTER JOIN + NULL 3VL and Postgres/MySQL/DuckDB/ClickHouse cross-transpilation).

### Checkpoint 7 (2026-11-27 21:11 +08:00) — GitHub Push Cadence, Upstream Main Verification & All-34-Dialect Comment/Whitespace Invariance Sweep
1. **Push After Every Commit (MANDATORY)**: Immediately pushed `83a58e3` (`C-1`) to `github ai-lab/sqlglot-hardening`; from now on run `git push github ai-lab/sqlglot-hardening` right after **every** commit.
2. **Verify Upstream Latest `origin/main` Before Every Fix**: Always `git fetch origin` and confirm upstream `tobymao/sqlglot` `origin/main` has not already fixed the bug before committing/fixing, to avoid duplicate work.
3. **Strict Execution Order**:
   - **Step 1**: Verify `origin/main` and merge **C-2** (`CONNECT BY` global `ClassVar` pollution) as standalone Commit #7 + push. *(DONE: `f4caa9b` merged & pushed!)*
   - **Step 2**: Run **ALL-34-Dialect Random Comment + Random Whitespace Semantic Invariance Fuzzing** (all comment types, nested/adversarial chars, plus random whitespace insertions/mutations/removals; AST must remain 100% invariant) and fix every real comment/whitespace lexer/parser bug discovered (starting with **C-1b** operator comment-delimiter stealing — Postgres `#--` silent `OR 1 = 1` execution, DuckDB `//*`, Postgres `||/*`/`|/*` — plus newly caught **WS-1** `1e5+2e3` & **WS-2** `$a+$b` dollar-quote destruction), 1 bug = 1 commit + push.
   - **Step 3**: Return to `merge_subqueries.py` (and subsequent optimizer P0s), 1 bug = 1 commit + push.
4. **Upgrade `UPSTREAM_CANDIDATES.md` Format**: Every critical/serious bug entry MUST include: (a) a **copy-paste runnable minimal Python reproducer** maintainers can run directly, (b) concrete **real-world hazard**, (c) **root cause & fix**, and (d) **backwards-compatibility impact**.
5. **Refresh `HOURLY_BRIEF.md`**: Keep `HOURLY_BRIEF.md` current (was stuck at 16:53).

### Checkpoint 8 (2026-11-27 21:41 +08:00) — Systematic Class-Attribute Immutability Snapshot Fuzzer
1. **Commit #7 (`f4caa9b` `C-2`) Landed & Pushed** with `reviewer-agent`'s mypyc-safe `Dialect().to_json_path` hook (`1,861/1,861` PASS, pushed to `github ai-lab/sqlglot-hardening`).
2. **Build Systematic Class-Attribute Immutability Snapshot Test (`tests/lab/test_class_state_immutability.py`)**:
   - **Import/Load-Time Gate**: Snapshot mutable class attributes on base classes (`Dialect`, `Parser`, `Tokenizer`, `Generator`, `TypeAnnotator`, `MappingSchema`) in a clean subprocess before loading all 34 dialects, then load every dialect and assert ZERO mutations (catches `G-1` `BigQuery.COERCES_TO` & `_Dialect.__new__` mutations).
   - **Runtime Fuzz Gate**: Deep-copy snapshot EVERY mutable class attribute (`dict`, `set`, `list`, and mutable `Expression` trees in typing tables) across ALL subclasses of `Dialect` / `Parser` / `Tokenizer` / `Generator` / `TypeAnnotator`, then run the full fuzz corpus + malformed/error-triggering SQL through `parse` / `transpile` / `optimize` / `annotate_types` across all 34 dialects under all `ErrorLevel` modes, and diff against the snapshot — any single mutated class attribute fails loudly.
3. **Upstream Check + 1 Bug = 1 Commit + Push**: Every class-state mutation bug uncovered by the snapshot fuzzer (starting with `G-1` and any new findings) gets verified against upstream `origin/main`, fixed cleanly 1 bug per commit, Red-Team `APPROVE`d, full-suite verified, and immediately pushed to `github ai-lab/sqlglot-hardening`.

### Checkpoint 9 (2026-11-27 22:11 +08:00) — Wrap Up Comment/Whitespace, Then Hazard-Ranked Optimizer Tier 1 (Live DB Silent Wrong Results First)
1. **Permanent Snapshot Fuzzer Confirmed**: Keep `tests/lab/test_class_state_immutability.py` permanently in the repo (`ab9909d`, merged & pushed to GitHub) so any future runtime or import-time class-attribute mutation fails immediately.
2. **Wrap Up Comment & Whitespace Phase First**: Finish **Commit #10 (`WS-1` `_scan_number`)** and **Commit #11 (`WS-2` `_scan_string` dollar-quote + permanent all-34-dialect Comment+Whitespace Invariance Fuzzer upgrade)** -> push both to GitHub.
3. **Return Immediately to Optimizer — Strictly Ranked by Hazard Tier**:
   - **Tier 1 (HIGHEST PRIORITY — Silent Wrong Data)**: Optimized SQL produces DIFFERENT rows from original SQL in real DuckDB/SQLite! **MANDATORY RULE**: Before fixing ANY Tier 1 bug, execute BOTH original & optimized SQL live in DuckDB/SQLite to verify the result mismatch, and include the exact runnable SQL + **both live DB outputs (`orig_rows` vs `opt_rows`)** in the commit message and `UPSTREAM_CANDIDATES.md`. Queue: `merge_subqueries` (BUG-1/S8, S12) -> `parser/simplify` B-1 (`ALL(arr)`/`SOME(arr)`) -> `unnest_subqueries` (B-2 `IN`+`HAVING`/`QUALIFY`/windowed `AggFunc`, B-3 scalar `GROUP BY` fanout, S4 tuple `IN`, S6 `EXISTS`+`UNNEST`, S7a `NOT EXISTS` NULL 3VL) -> `simplify`/`canonicalize` (B-4/B-5 SQLite numeric `+`) -> `eliminate_subqueries` (B-6 correlated hoisting / `RECURSIVE` / `RAND()`).
   - **Tier 2 (Errors / Crashes)**: `pushdown_projections` B-8 (`QUALIFY` `BinderException`), `scope`/`qualify_columns` B-9 (`LATERAL`/`UNNEST` `OptimizeError`), parser/generator crashes (`jsonpath.py` EOF, `Filter+OVER`, `JSONPathRecursive`), plus pre-audited `G-3`/`G-4`/`G-5`.
   - **Tier 3 (Cosmetic / Suboptimal but Correct)**: Lowest priority.
4. **Always Verify `origin/main` + Push Every Commit + Refresh `HOURLY_BRIEF.md`**.

### Checkpoint 10 (2026-11-27 23:11 +08:00) — Live Verification of `simplify_equality` (`exp.Is` `negate=True`) & Dedicated Negation-Preservation Optimizer Fuzzer
1. **Live DuckDB/SQLite/Postgres Fact-Check on `simplify_equality` (`exp.Is` `negate=True`)**:
   - Confirmed **`IS NOT NULL` is NOT flipped to `IS NULL`**: `parser.py:6545` only emits `exp.Is(..., negate=True)` for Postgres `IS NOT NULL`/`NOTNULL`, where `r = exp.Null()` exits `simplify_equality` safely at `L1264`. SQLite `x + 1 IS NOT 3` parses as `exp.NullSafeNEQ` (untouched), and DuckDB/Postgres `IS NOT DISTINCT FROM` parses as `exp.NullSafeEQ` (untouched). All 50 curated negation queries passed live DuckDB/SQLite/Postgres checks with 0 flips.
   - **Real AST-level bug still confirmed**: programmatically constructed `exp.Is(this=exp.Add(x, 1), expression=3, negate=True)` (`x + 1 IS NOT 3`) DOES silently lose `negate=True` and flip to `x IS 2` under `simplify()` -> keep fix in `simplify.py` (`B-4`) commit (skip `exp.Is` in `simplify_equality`).
2. **Add Dedicated Negation-Preservation Differential Optimizer Fuzzer**:
   - Add a dedicated fuzz category in `tests/lab/` generating random predicates with `NOT`, `IS NOT`, `IS NOT NULL`, `IS NOT TRUE/FALSE`, `IS NOT DISTINCT FROM`, `NOT LIKE`, `NOT BETWEEN`, `NOT IN`, `NOT EXISTS`, `NOT (x op ALL/ANY/SOME)`, nested De Morgan `NOT (A AND/OR B)`, and `NOT NOT`, running `optimize()` and verifying exact row equivalence against **live DuckDB & SQLite**.
3. **Commit #12 (`4f8b7d9` `merge_subqueries.py` BUG-1/S8) Landed & Pushed** (`1,887/1,887` PASS, Red-Team `APPROVE`) + `HOURLY_BRIEF.md` refreshed.

### Checkpoint 11 (2026-11-28 02:40 +08:00) — Security Classification & Attack-Surface Docs + Transition to Tier 2 Crashes
1. **Commit #14 (`4208355` `simplify.py` `B-4` + `exp.Is` `negate=True` guard + permanent `tests/lab/test_negation_fuzzer.py`) Landed & Pushed** (`1,899/1,899` PASS, 8th consecutive first-try `APPROVE`).
2. **Dedicated `[SECURITY / CRITICAL]` Section in `UPSTREAM_CANDIDATES.md`**: Elevate all security-relevant parser/lexer vulnerabilities (`C-1` nested comment full-table `DELETE`, `C-1b` `#--` comment-body `OR 1 = 1` execution & parser differential, `WS-2` `$a+$b` `FROM`/`WHERE` blinding, `C-2` cross-tenant persistent process poisoning) into a dedicated Security section with explicit **Attack Surface** analysis (which user-input paths & architectures hit them).
3. **Transition to Tier 2 Crashes Right After In-Flight Commit #15 (`OJ-1`)**: Finish in-flight Commit #15 (`optimize_joins.py` `OJ-1` — also fixes `JOIN ... USING` crash), then immediately pivot to **Tier 2 Crashes** (1 bug = 1 commit + immediate `git push github`): `jsonpath.py` EOF `IndexError`, `generator.py` `Filter + OVER` 5-dialect `AttributeError`, `JSONPathRecursive` 18-dialect `ValueError`, `pushdown_projections.py` `B-8`, `scope.py`/`qualify_columns.py` `B-9`, `eliminate_subqueries.py` `B-6a–d`, `unnest_subqueries.py` `S4`/`B-2d–e`, parser crashes (`_kv_to_prop_eq`, `build_var_map`, `() => 1`), and `G-3`/`G-4`/`G-5`.

### Checkpoint 12 (2026-11-28 03:10 +08:00) — Finish Tier 2 Crash Sweep, Then Pivot to Parsing Performance (Pillar 3)
1. **Commit #16 (`2cf587b` `jsonpath.py`, 77 -> 0 crashes) Landed & Pushed** (`1,911/1,911` PASS, 10th consecutive first-try `APPROVE`).
2. **Finish Focused Tier 2 Crash Sweep First**: Clear the pre-audited Tier 2 crash batch (`generator.py:ordered_sql`, `generator.py:JSONPathPart`, `parser.py` `_kv_to_prop_eq`/`build_var_map`/`() => 1`/Snowflake lambdas, dialect builders ClickHouse `VALUES ()`/Postgres `LEVENSHTEIN_LESS_EQUAL()`/`GENERATE_SERIES`, `pushdown_projections.py` `B-8`, `scope.py`/`qualify_columns.py` `B-9`), 1 focused crash cluster = 1 commit + immediate `git push github`.
3. **Pivot to Parsing & Tokenizing Performance Immediately After Tier 2 Clears**:
   - Profile `TokenizerCore` (`tokenizer_core.py`) & `Parser` (`parser.py`) on `analytical_10k` (baseline locked at `1,834.5 ms` parse / `2,350.9 ms` transpile in `benchmarks/lab/baseline_round1.json`) and `benchmarks/parse.py` using `cProfile` to locate true hotspots.
   - **HARD EQUIVALENCE GATE**: 100% identical AST and SQL output across ALL 33 dialects and ALL test corpora (SHA-256 byte-for-byte identity on `bench_large_sql.py` + 100% full `unittest` + mypyc compatibility + zero external deps).
   - **HARD TIMING GATE**: Record same-hardware before/after timings in `HOURLY_BRIEF.md`; immediately roll back any micro-tweak that yields no measurable speedup. Keep single-heavy-process / concurrency `<= 2` host guardrail!

### Checkpoint 13 (2026-11-28 03:40 +08:00) — Mandatory 5x Fresh-Seed "Look-Back" Mega-Fuzz Gate Between Tier 2 & Pillar 3 Performance
1. **Finish Tier 2 Crash Sweep** (#19 `parser.py` crashes -> #20 dialect builder crashes -> #21 `pushdown_projections.py` `B-8` -> #22 `scope.py`/`qualify_columns.py` `B-9`), pushing each commit immediately to `github ai-lab/sqlglot-hardening`.
2. **Mandatory 5x Fresh-Seed "Look-Back" Mega-Fuzz (BEFORE starting Pillar 3 Performance)**:
   - Run ALL 5 invariant/differential fuzzers together at **5x scale on brand-new random seeds** (single-threaded / 1 heavy process at a time to stay inside host memory guardrail):
     1. All-33-dialect Comment Invariance Fuzzer (5x iterations, fresh seed)
     2. All-33-dialect Whitespace Invariance Fuzzer (5x iterations, fresh seed)
     3. Live DuckDB/SQLite/Postgres Negation-Preservation Differential Optimizer Fuzzer (5x iterations, fresh seed)
     4. 34-dialect Class-Attribute Immutability Snapshot Fuzzer (`--heavy` mode across 177 classes / 1,523 mutable attrs)
     5. Malformed JSONPath Crash Fuzzer (5x = 3,000+ fresh-seed inputs)
   - Verify ZERO cross-fix interference and ZERO missed edge cases; if any new bug surfaces, triage & fix it by hazard tier before touching performance!
3. **Then Launch Pillar 3 Parsing Performance**: `analytical_10k` baseline (`1,834.5 ms` parse / `2,350.9 ms` transpile), `cProfile`-driven, 100% AST & SHA-256 output identity across all dialects, same-hardware before/after numbers in `HOURLY_BRIEF.md`.

### Checkpoint 14 (2026-11-28 04:10 +08:00) — Proactive Subagent Context Rotation & Look-Back Reporting Gate
1. **Proactive Subagent Rotation Policy (MANDATORY)**: Periodically check each resident subagent's context token usage (`cache_read_tokens + input_tokens` in transcript tail). When any subagent approaches ~250K+ tokens (before risking a ~320K+ stall), capture its key architectural/working points into `MEMORY.md` and proactively rotate to a fresh instance of the same role.
2. **Exact Sequence**: Commit #20 (`clickhouse.py`/`postgres.py`, in final review) -> Commit #21 (`pushdown_projections.py` `B-8`) -> Commit #22 (`scope.py`/`qualify_columns.py` `B-9`) -> **5-Fuzzer 5x Fresh-Seed "Look-Back" Mega-Fuzz** (log exact case count & findings for every one of the 5 fuzzers in `HOURLY_BRIEF.md`) -> if clean, immediately launch **Pillar 3 Parsing & Tokenizing Performance** (`analytical_10k` baseline, 100% AST & SHA-256 identity across all dialects, same-hardware before/after timings in `HOURLY_BRIEF.md`). Push every commit to `github ai-lab/sqlglot-hardening`.

### Checkpoint 15 (2026-11-28 05:41 +08:00) — Mandatory Quality Spot-Check, >=3 Red-Team Risk Fixes & Focused Fuzzer/Perf Discipline
1. **API Recovery & Full 3-Slot Fresh Rotation**: Recovered cleanly from ~1h20m upstream HTTP 400 API outage (`04:20–05:40`); all 3 resident subagents (`sql-compiler-agent` `15245df0`, `sql-fuzz-bench-agent` `2b8579d7`, `reviewer-agent` `b3c41208`) rotated fresh with full handoff persisted in `MEMORY.md`.
2. **Mandatory Red-Team Quality Spot-Check (IMMEDIATE PRIORITY — Pause New Features Until Cleared)**:
   - Audit all commits on `ai-lab/sqlglot-hardening` (`ba06510..HEAD` + uncommitted Commit #20) across 4 focus areas: (a) NULL 3-valued logic simplification, (b) `LEFT JOIN` / `OUTER JOIN` predicate pushdown & join semantics, (c) dialect quoting/identifier/comment/parser regressions, (d) `# type: ignore` mypy bypasses (confirmed `0` added across all 19 commits).
   - Fix Commit #20's `postgres.py:107` `args.pop()` 7-arg silent drop caught by Red-Team + ALL >=3 additional real defects surfaced by fresh `reviewer-agent`, each with live `sqlite3`/DuckDB repro tests, full `unittest`, Red-Team `APPROVE`, and immediate `git push github ai-lab/sqlglot-hardening` (no force push, no `--no-verify`, never push to `origin`).
3. **Post-Audit Sequence**: Land `B-8` (`pushdown_projections.py`) & `B-9` (`scope.py`/`qualify_columns.py`) -> run **5x Fresh-Seed Look-Back Mega-Fuzz** (amplified on nested CTE + window + OUTER JOIN + NULL 3VL + Postgres/MySQL/DuckDB/ClickHouse cross-dialect boundaries) and log per-fuzzer counts/findings in `HOURLY_BRIEF.md` -> pivot to **Pillar 3 Parsing Performance** (`analytical_10k` same-hardware before/after timings, 100% AST/SHA-256 identity, immediate rollback of ineffective tweaks).

### Checkpoint 16 (2026-11-28 18:38 +08:00) — Ephemeral Subagent Model, 15-Min Silent Heartbeat & Immediate 5x Fresh-Seed Look-Back -> Parsing Performance
1. **Workflow Upgrade (User Directive)**:
   - **Heartbeat**: Replaced 5-min daemon with **15-minute** heartbeat (`*/15 * * * *`, `IsDaemon: true`). On idle tick, end turn immediately with zero tool calls and zero chat repetition.
   - **HOURLY_BRIEF.md**: Update ONLY on commits, milestones, or new decisions.
   - **Ephemeral Task-Scoped Subagents**: Retired persistent 3-slot subagents (all progress & 7 live-verified Red-Team findings F1–F7 archived in `MEMORY.md`). Spawn fresh **`DeepCoder`** (coding/tests/perf) and **`DeepInvestigator`** (investigation / mandatory read-only pre-commit diff review -> `APPROVE`) with `Model="inherit"` per independent task; parallelize non-conflicting tasks while respecting single-heavy-process host guardrail.
2. **Branch & Tree Verified Clean**: `ai-lab/sqlglot-hardening` @ `bb9b74b` (synced 1:1 with `github/ai-lab/sqlglot-hardening`, 20 commits pushed, 0 uncommitted tracked changes).
3. **Immediate Execution Order**:
   - **Now**: Run all **5 Look-Back Fuzzers** together at **5x scale on brand-new seeds** (Comment Invariance, Whitespace Invariance, Negation-Preservation Differential, Class-Attribute Immutability `--heavy`, Malformed JSONPath Crash); log exact case count & findings per fuzzer in `HOURLY_BRIEF.md`; fix any surfaced defects (and evaluate queued Red-Team findings F1–F7 by severity).
   - **Next**: Pivot immediately into **Pillar 3 Parsing & Tokenizing Performance** (`analytical_10k` baseline `1,834.5 ms` parse / `2,350.9 ms` transpile, `cProfile`-guided, 100% AST & SHA-256 identity across all dialects, same-hardware before/after timings logged in `HOURLY_BRIEF.md`, rollback ineffective tweaks).

### Checkpoint 17 (2026-11-28 19:36 +08:00) — Pillar 3 Approved Merge Order & 33-Dialect Byte-for-Byte AST Gate
1. **5x Fresh-Seed Look-Back Complete (5/5 CLEAN)**: `36,210` cases/ops across all 5 fuzzers -> `0` failures, recorded in `HOURLY_BRIEF.md`.
2. **Approved Pillar 3 Landing Order**: **Batch 1 `sqlglot/tokenizer_core.py` (39.7% of `analytical_10k:parse`, most independent & bit-for-bit verifiable) -> Batch 2 `sqlglot/parser.py` (47.4%) -> Batch 3 `sqlglot/expressions/core.py` (12.6%)**.
3. **Hard Gates Per Commit**: Every single performance commit MUST pass (a) 33-dialect + full-corpus byte-for-byte Token/AST/SQL identity gate (`scratch/ast_identity_gate.py`), (b) same-hardware before/after timings vs `perf_baseline_pre_p3.json` (rollback ineffective tweaks), (c) full `ruff`/`mypy`/`unittest`, (d) fresh read-only `DeepInvestigator` diff review `APPROVE`, and (e) immediate `git push github ai-lab/sqlglot-hardening` + `HOURLY_BRIEF.md` update.









