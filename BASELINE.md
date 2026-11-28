# BASELINE.md — SQLGlot Hardening Lab Baseline

**Captured**: 2026-11-27 12:18–12:20 +08:00
**Branch**: `ai-lab/sqlglot-hardening` (base commit: `ba06510` — `fix(postgres): infer integer literal types by value (#9373)`)
**Environment**: Windows, `.venv` CPython 3.12.14, pure Python mode (no `.pyd`/`.so` `sqlglotc` extension loaded)
**Dev Tooling**: `ruff 0.15.6`, `mypy 2.4.1`, `duckdb 2.0.1`, `pandas 3.1.1`, `pyperf 2.11.0`, `sqlglot 30.35.1.dev33`

---

## 1. Native Test Suite, Linting & Static Type Baseline

| Check | Command | Result | Details |
| :--- | :--- | :--- | :--- |
| Native `unittest` (pure Python) | `.venv/Scripts/python.exe -m unittest` | **PASS** | **1,812 tests** in **190.30s** (`OK`, 0 failures, 0 errors) |
| `ruff check` | `.venv/Scripts/ruff.exe check .` | **PASS** | `All checks passed!` |
| `ruff format --check` | `.venv/Scripts/ruff.exe format --check .` | **PASS** | `258 files already formatted` |
| `mypy` | `.venv/Scripts/mypy.exe sqlglot tests` | **PASS** | `Success: no issues found in 251 source files` |

---

## 2. Native Parse & Transpile Benchmarks (`benchmarks/parse.py --sqlglot-only`)

Best of 5 runs (pure Python):

| Query | Parse (sec) | Parse (human) | Transpile (sec) | Transpile (human) |
| :--- | ---: | ---: | ---: | ---: |
| `tpch` | 0.004543 | 4.54 ms | 0.005497 | 5.50 ms |
| `short` | 0.000326 | 326.2 us | 0.000411 | 411.4 us |
| `deep_arithmetic` | 0.013378 | 13.38 ms | 0.016390 | 16.39 ms |
| `large_in` | 0.841878 | 841.88 ms | 0.896258 | 896.26 ms |
| `values` | 1.026655 | 1.03 sec | 0.979472 | 979.47 ms |
| `many_joins` | 0.018402 | 18.40 ms | 0.024362 | 24.36 ms |
| `many_unions` | 0.070831 | 70.83 ms | 0.091290 | 91.29 ms |
| `nested_subqueries` | 0.002033 | 2.03 ms | 0.002708 | 2.71 ms |
| `many_columns` | 0.023351 | 23.35 ms | 0.022069 | 22.07 ms |
| `large_case` | 0.074091 | 74.09 ms | 0.071437 | 71.44 ms |
| `complex_where` | 0.051109 | 51.11 ms | 0.065399 | 65.40 ms |
| `many_ctes` | 0.035221 | 35.22 ms | 0.035445 | 35.45 ms |
| `many_windows` | 0.038929 | 38.93 ms | 0.040488 | 40.49 ms |
| `nested_functions` | 0.000894 | 893.6 us | 0.001161 | 1.16 ms |
| `large_strings` | 0.008892 | 8.89 ms | 0.012067 | 12.07 ms |
| `many_numbers` | 0.206150 | 206.15 ms | 0.206239 | 206.24 ms |
| **Total (sum of 16 queries)** | **2.416773** | **2.42 sec** | **2.470174** | **2.47 sec** |

---

## 3. Native Optimize Benchmark (`benchmarks/optimize.py --fast`)

| Benchmark | Mean ± Std Dev |
| :--- | ---: |
| `optimize_tpch` | 563 ms ± 45 ms |
| `optimize_condition_10` | 3.75 ms ± 0.58 ms |
| `optimize_condition_100` | 42.4 ms ± 3.5 ms |
| `optimize_condition_1000` | 517 ms ± 90 ms |

---

## 4. Lab Large-SQL Benchmark Baseline (`benchmarks/lab/bench_large_sql.py`, saved in `benchmarks/lab/baseline_round1.json`)

| Workload | Lines | Parse median (best) | Transpile median (best) | Optimize median (best) | Peak RAM |
| :--- | ---: | ---: | ---: | ---: | ---: |
| `analytical_10k` | 10,772 | 1,834.5 ms (1,672.5 ms) | 2,350.9 ms (2,103.3 ms) | — | 43.24 MB |
| `massive_in_list` | 1 | 1,415.2 ms (1,377.1 ms) | 1,737.9 ms (1,498.7 ms) | — | 52.14 MB |
| `massive_values` | 2,501 | 1,344.8 ms (1,312.9 ms) | 1,367.5 ms (1,356.4 ms) | — | 40.27 MB |
| `massive_union_all` | 1,199 | 494.8 ms (403.1 ms) | 501.1 ms (493.3 ms) | — | 12.23 MB |
| `massive_case_when` | 2,005 | 473.6 ms (451.1 ms) | 470.1 ms (421.6 ms) | — | 13.41 MB |
| `massive_projection` | 2,502 | 807.1 ms (739.5 ms) | 782.3 ms (757.3 ms) | — | 19.91 MB |
| `large_optimize` | 347 | 34.9 ms (28.8 ms) | 41.1 ms (30.9 ms) | 874.9 ms (778.7 ms) | 2.92 MB |
