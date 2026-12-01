from __future__ import annotations

import argparse
import collections
import dataclasses
import datetime
import decimal
import importlib.util
import math
import random
import sqlite3
import sys
import time
import unittest
from collections.abc import Callable, Sequence
from typing import Any

import sqlglot
from sqlglot import exp
from sqlglot.executor import execute as sqlglot_execute
from sqlglot.executor.table import Table as ExecutorTable
from sqlglot.optimizer import RULES, optimize
from sqlglot.optimizer.annotate_types import annotate_types
from sqlglot.optimizer.canonicalize import canonicalize
from sqlglot.optimizer.eliminate_joins import eliminate_joins
from sqlglot.optimizer.eliminate_subqueries import eliminate_subqueries
from sqlglot.optimizer.merge_subqueries import merge_subqueries
from sqlglot.optimizer.optimize_joins import optimize_joins
from sqlglot.optimizer.pushdown_predicates import pushdown_predicates
from sqlglot.optimizer.pushdown_projections import pushdown_projections
from sqlglot.optimizer.qualify import qualify
from sqlglot.optimizer.simplify import simplify
from sqlglot.optimizer.unnest_subqueries import unnest_subqueries
from tests.lab.ddmin import minimize_sql

# ---------------------------------------------------------------------------
# Rich multi-type schemas & adversarial edge datasets
# ---------------------------------------------------------------------------

DUCKDB_SCHEMA: dict[str, dict[str, str]] = {
    "t_main": {
        "id": "INT",
        "grp": "INT",
        "ival": "INT",
        "bval": "BIGINT",
        "fval": "DOUBLE",
        "decval": "DECIMAL(10, 2)",
        "sval": "VARCHAR",
        "flag": "BOOLEAN",
        "dt": "DATE",
        "ts": "TIMESTAMP",
    },
    "t_dim": {
        "id": "INT",
        "grp": "INT",
        "code": "VARCHAR",
        "score": "DOUBLE",
        "dec_score": "DECIMAL(10, 2)",
        "active": "BOOLEAN",
        "dt": "DATE",
    },
    "t_rel": {
        "id": "INT",
        "ref_id": "INT",
        "grp": "INT",
        "weight": "INT",
        "label": "VARCHAR",
        "flag": "BOOLEAN",
    },
    "t_empty": {
        "id": "INT",
        "ref_id": "INT",
        "grp": "INT",
        "weight": "INT",
        "label": "VARCHAR",
        "flag": "BOOLEAN",
    },
    "t_nulls": {
        "id": "INT",
        "ref_id": "INT",
        "grp": "INT",
        "weight": "INT",
        "label": "VARCHAR",
        "flag": "BOOLEAN",
    },
    "t_nested": {
        "id": "INT",
        "grp": "INT",
        "arr": "ARRAY<INT>",
        "st": "STRUCT<a INT, b VARCHAR>",
    },
}

SQLITE_SCHEMA: dict[str, dict[str, str]] = {
    "t_main": {
        "id": "INT",
        "grp": "INT",
        "ival": "INT",
        "bval": "BIGINT",
        "fval": "REAL",
        "decval": "REAL",
        "sval": "TEXT",
        "flag": "INT",
        "dt": "TEXT",
        "ts": "TEXT",
    },
    "t_dim": {
        "id": "INT",
        "grp": "INT",
        "code": "TEXT",
        "score": "REAL",
        "dec_score": "REAL",
        "active": "INT",
        "dt": "TEXT",
    },
    "t_rel": {
        "id": "INT",
        "ref_id": "INT",
        "grp": "INT",
        "weight": "INT",
        "label": "TEXT",
        "flag": "INT",
    },
    "t_empty": {
        "id": "INT",
        "ref_id": "INT",
        "grp": "INT",
        "weight": "INT",
        "label": "TEXT",
        "flag": "INT",
    },
    "t_nulls": {
        "id": "INT",
        "ref_id": "INT",
        "grp": "INT",
        "weight": "INT",
        "label": "TEXT",
        "flag": "INT",
    },
}

EXECUTOR_SCHEMA: dict[str, dict[str, str]] = {
    name: dict(cols) for name, cols in DUCKDB_SCHEMA.items() if name != "t_nested"
}

DUCKDB_OPT_SCHEMA: dict[str, object] = dict(DUCKDB_SCHEMA)
SQLITE_OPT_SCHEMA: dict[str, object] = dict(SQLITE_SCHEMA)
EXECUTOR_OPT_SCHEMA: dict[str, object] = dict(EXECUTOR_SCHEMA)

D1 = datetime.date(2024, 1, 1)
D2 = datetime.date(2024, 1, 15)
D3 = datetime.date(2024, 6, 30)
D4 = datetime.date(2024, 12, 31)

TS1 = datetime.datetime(2024, 1, 1, 0, 0, 0)
TS2 = datetime.datetime(2024, 1, 15, 12, 30, 0)
TS3 = datetime.datetime(2024, 6, 30, 8, 15, 45)
TS4 = datetime.datetime(2024, 12, 31, 23, 59, 59)

T_MAIN_ROWS: tuple[tuple[Any, ...], ...] = (
    (1, 1, 10, 10000000010, 1.5, decimal.Decimal("1.50"), "a", True, D1, TS1),
    (1, 1, 10, 10000000010, 1.5, decimal.Decimal("1.50"), "a", True, D1, TS1),  # exact duplicate
    (2, 1, 0, 0, 0.0, decimal.Decimal("0.00"), "0", False, D2, TS2),
    (3, 1, -5, -50, -2.5, decimal.Decimal("-2.50"), "A", True, D2, TS2),
    (4, 2, None, 20, 1.5, decimal.Decimal("1.50"), "1.5", False, D3, TS3),
    (5, None, 20, None, None, None, " 10 ", None, None, None),
    (None, 2, 15, 15, 10.0, decimal.Decimal("10.00"), "", True, D4, TS4),
    (None, None, None, None, None, None, None, None, None, None),  # all-NULL row
    (6, 3, -1, 1, -0.5, decimal.Decimal("-0.50"), "2024-01-15", False, D3, TS3),
    (7, 2, 10, 10, 10.0, decimal.Decimal("10.00"), "ab", True, D1, TS2),
)

T_DIM_ROWS: tuple[tuple[Any, ...], ...] = (
    (1, 1, "a", 1.5, decimal.Decimal("1.50"), True, D1),
    (1, 1, "A", 2.0, decimal.Decimal("2.00"), False, D2),  # duplicate id -> 1-to-many
    (2, 1, "0", 0.0, decimal.Decimal("0.00"), True, D2),
    (3, 2, "1.5", -1.5, decimal.Decimal("-1.50"), None, D3),
    (4, 2, "", None, None, True, None),
    (None, 1, " 10 ", 10.0, decimal.Decimal("10.00"), False, D4),
    (8, 4, None, 3.25, decimal.Decimal("3.25"), False, D1),  # unmatched id & grp
)

T_REL_ROWS: tuple[tuple[Any, ...], ...] = (
    (1, 1, 1, 5, "a", True),
    (2, 1, 1, -2, "A", False),
    (3, 2, 2, 0, "", True),
    (4, None, 2, 10, "1.5", True),
    (5, 8, None, None, None, None),
    (None, 3, 1, 1, " 10 ", False),
)

T_EMPTY_ROWS: tuple[tuple[Any, ...], ...] = ()

T_NULLS_ROWS: tuple[tuple[Any, ...], ...] = (
    (None, None, None, None, None, None),
    (None, None, None, None, None, None),
)

T_NESTED_ROWS: tuple[tuple[Any, ...], ...] = (
    (1, 1, [1, 2, None], {"a": 1, "b": "a"}),
    (2, 1, [], {"a": None, "b": ""}),
    (3, 2, None, None),
    (4, 2, [0, -1, 1], {"a": 0, "b": None}),
    (5, None, [2], {"a": 2, "b": "1.5"}),
)

TYPED_TABLE_DATA: dict[str, tuple[tuple[Any, ...], ...]] = {
    "t_main": T_MAIN_ROWS,
    "t_dim": T_DIM_ROWS,
    "t_rel": T_REL_ROWS,
    "t_empty": T_EMPTY_ROWS,
    "t_nulls": T_NULLS_ROWS,
}


def _to_sqlite_val(v: Any) -> Any:
    if isinstance(v, bool):
        return int(v)
    if isinstance(v, decimal.Decimal):
        return float(v)
    if isinstance(v, datetime.datetime):
        return v.isoformat(sep=" ")
    if isinstance(v, datetime.date):
        return v.isoformat()
    return v


def _to_executor_val(v: Any) -> Any:
    if isinstance(v, decimal.Decimal):
        return float(v)
    return v


def has_duckdb() -> bool:
    return importlib.util.find_spec("duckdb") is not None


# ---------------------------------------------------------------------------
# Type-aware result canonicalization & equivalence checking
# ---------------------------------------------------------------------------


def _canon_val(v: Any, coerce_bool: bool = False) -> tuple[int, Any]:
    if v is None:
        return (0, 0)
    if isinstance(v, bool):
        return (2, float(int(v))) if coerce_bool else (1, int(v))
    if isinstance(v, (int, float, decimal.Decimal)):
        fv = float(v)
        if math.isnan(fv):
            return (4, "nan")
        if math.isinf(fv):
            return (5, 1 if fv > 0 else -1)
        return (2, 0.0 if fv == 0.0 else round(fv, 7))
    if isinstance(v, datetime.datetime):
        return (7, v.isoformat(sep=" "))
    if isinstance(v, datetime.date):
        return (8, v.isoformat())
    if isinstance(v, (list, tuple)):
        return (6, tuple(_canon_val(x, coerce_bool=coerce_bool) for x in v))
    if isinstance(v, dict):
        return (
            9,
            tuple(
                (str(k), _canon_val(val, coerce_bool=coerce_bool)) for k, val in sorted(v.items())
            ),
        )
    if isinstance(v, (bytes, bytearray)):
        return (10, bytes(v))
    return (3, str(v))


def _canon_rows(rows: Sequence[Sequence[Any]], coerce_bool: bool = False) -> list[tuple[Any, ...]]:
    return [tuple(_canon_val(v, coerce_bool=coerce_bool) for v in row) for row in rows]


def _has_deterministic_order(sql: str, dialect: str, rows: Sequence[Sequence[Any]]) -> bool:
    """True if a top-level ORDER BY exists and covers every projected output expression."""
    try:
        tree = sqlglot.parse_one(sql, read=dialect)
    except Exception:
        return False
    order = tree.args.get("order")
    if order is None:
        return False
    if len(rows) <= 1:
        return True

    query = tree.unnest()
    if not isinstance(query, exp.Query):
        return False
    selects = query.selects
    if not selects or any(s.is_star for s in selects):
        return False

    order_exprs: list[exp.Expr] = []
    order_names: set[str] = set()
    order_ordinals: set[int] = set()
    for ordered_item in order.expressions:
        key = ordered_item.this
        if key is None:
            continue
        unwrapped = key.unnest()
        order_exprs.append(unwrapped)
        if isinstance(unwrapped, exp.Literal) and unwrapped.is_int:
            pos = int(unwrapped.to_py())
            if 1 <= pos <= len(selects):
                order_ordinals.add(pos)
        elif isinstance(unwrapped, exp.Column) and not unwrapped.table:
            order_names.add(unwrapped.name.lower())

    alias_counts = collections.Counter(s.alias_or_name.lower() for s in selects if s.alias_or_name)
    is_set_op = isinstance(query, exp.SetOperation)

    for idx, proj in enumerate(selects, start=1):
        if idx in order_ordinals:
            continue
        out_name = proj.alias_or_name.lower() if proj.alias_or_name else ""
        if out_name and alias_counts[out_name] == 1 and out_name in order_names:
            continue
        if not is_set_op:
            unaliased = proj.unalias().unnest()
            if any(unaliased == oe for oe in order_exprs):
                continue
        return False

    return True


def results_equal(
    left: Sequence[Sequence[Any]],
    right: Sequence[Sequence[Any]],
    ordered: bool = False,
    coerce_bool: bool = False,
) -> bool:
    c_left = _canon_rows(left, coerce_bool=coerce_bool)
    c_right = _canon_rows(right, coerce_bool=coerce_bool)
    if ordered:
        return c_left == c_right
    return collections.Counter(c_left) == collections.Counter(c_right)


# ---------------------------------------------------------------------------
# Engine runners (DuckDB 2.0.1, SQLite 3.53.1, sqlglot.executor)
# ---------------------------------------------------------------------------


class SQLiteRunner:
    def __init__(self) -> None:
        self.conn = sqlite3.connect(":memory:")
        self._load_tables()

    def _load_tables(self) -> None:
        cur = self.conn.cursor()
        for table, cols in SQLITE_SCHEMA.items():
            col_defs = ", ".join(f"{c} {t}" for c, t in cols.items())
            cur.execute(f"CREATE TABLE {table} ({col_defs})")
            rows = [tuple(_to_sqlite_val(v) for v in r) for r in TYPED_TABLE_DATA[table]]
            if rows:
                placeholders = ", ".join("?" for _ in cols)
                cur.executemany(f"INSERT INTO {table} VALUES ({placeholders})", rows)
        self.conn.commit()

    def execute(self, sql: str) -> list[tuple[Any, ...]]:
        cur = self.conn.cursor()
        cur.execute(sql)
        return list(cur.fetchall())

    def close(self) -> None:
        self.conn.close()


class DuckDBRunner:
    def __init__(self) -> None:
        import duckdb

        self.conn = duckdb.connect(":memory:")
        self._load_tables()

    def _load_tables(self) -> None:
        for table, cols in DUCKDB_SCHEMA.items():
            if table == "t_nested":
                continue
            col_defs = ", ".join(f"{c} {t}" for c, t in cols.items())
            self.conn.execute(f"CREATE TABLE {table} ({col_defs})")
            rows = TYPED_TABLE_DATA[table]
            if rows:
                placeholders = ", ".join("?" for _ in cols)
                self.conn.executemany(f"INSERT INTO {table} VALUES ({placeholders})", rows)
        self.conn.execute(
            "CREATE TABLE t_nested (id INT, grp INT, arr INT[], st STRUCT(a INT, b VARCHAR))"
        )
        self.conn.executemany("INSERT INTO t_nested VALUES (?, ?, ?, ?)", T_NESTED_ROWS)

    def execute(self, sql: str) -> list[tuple[Any, ...]]:
        return list(self.conn.execute(sql).fetchall())

    def close(self) -> None:
        self.conn.close()


def build_executor_tables() -> dict[str, ExecutorTable]:
    tables: dict[str, ExecutorTable] = {}
    for name, cols in EXECUTOR_SCHEMA.items():
        rows = [tuple(_to_executor_val(v) for v in r) for r in TYPED_TABLE_DATA[name]]
        tables[name] = ExecutorTable(columns=tuple(cols.keys()), rows=rows)
    return tables


def run_sqlglot_executor(
    sql: str,
    tables: dict[str, ExecutorTable],
    dialect: str = "duckdb",
) -> list[tuple[Any, ...]]:
    table = sqlglot_execute(sql, schema=EXECUTOR_OPT_SCHEMA, dialect=dialect, tables=tables)
    return [tuple(row) for row in table.rows]


# ---------------------------------------------------------------------------
# Differential oracle + pass-by-pass bisection + ddmin shrinking
# ---------------------------------------------------------------------------


@dataclasses.dataclass
class DiffFinding:
    engine: str
    dialect: str
    family: str
    kind: str  # result_mismatch | order_mismatch | optimized_exec_error | optimize_exception | executor_mismatch | executor_crash
    detail: str
    original_sql: str
    optimized_sql: str
    culprit_rule: str | None = None
    pre_rule_sql: str = ""
    post_rule_sql: str = ""
    original_rows: list[tuple[Any, ...]] | None = None
    optimized_rows: list[tuple[Any, ...]] | None = None


@dataclasses.dataclass
class BisectResult:
    culprit_rule: str
    pre_rule_sql: str
    post_rule_sql: str
    detail: str


def bisect_optimizer_rules(
    sql: str,
    schema: dict[str, object],
    dialect: str,
    run_fn: Callable[[str], list[tuple[Any, ...]]],
    expected_rows: list[tuple[Any, ...]],
    ordered: bool,
) -> BisectResult | None:
    prev_sql = sql
    for idx in range(1, len(RULES) + 1):
        prefix = RULES[:idx]
        rule_name = getattr(RULES[idx - 1], "__name__", repr(RULES[idx - 1]))
        try:
            opt_sql = optimize(sql, schema=schema, dialect=dialect, rules=prefix).sql(
                dialect=dialect
            )
        except Exception as exc:
            return BisectResult(
                culprit_rule=rule_name,
                pre_rule_sql=prev_sql,
                post_rule_sql="",
                detail=f"optimize_exception: {type(exc).__name__}: {exc}",
            )
        try:
            rows = run_fn(opt_sql)
        except Exception as exc:
            return BisectResult(
                culprit_rule=rule_name,
                pre_rule_sql=prev_sql,
                post_rule_sql=opt_sql,
                detail=f"exec_error: {type(exc).__name__}: {exc}",
            )
        if not results_equal(expected_rows, rows, ordered=False):
            return BisectResult(
                culprit_rule=rule_name,
                pre_rule_sql=prev_sql,
                post_rule_sql=opt_sql,
                detail="result_mismatch",
            )
        if ordered and not results_equal(expected_rows, rows, ordered=True):
            return BisectResult(
                culprit_rule=rule_name,
                pre_rule_sql=prev_sql,
                post_rule_sql=opt_sql,
                detail="order_mismatch",
            )
        prev_sql = opt_sql
    return None


def check_optimizer_diff(
    sql: str,
    engine: str,
    dialect: str,
    schema: dict[str, object],
    run_fn: Callable[[str], list[tuple[Any, ...]]],
    family: str = "custom",
    bisect: bool = False,
    allow_orig_error: bool = True,
    precomputed_orig_rows: list[tuple[Any, ...]] | None = None,
) -> DiffFinding | None:
    if precomputed_orig_rows is not None:
        orig_rows = precomputed_orig_rows
    else:
        try:
            orig_rows = run_fn(sql)
        except Exception as exc:
            if not allow_orig_error:
                return DiffFinding(
                    engine=engine,
                    dialect=dialect,
                    family=family,
                    kind="orig_exec_error",
                    detail=f"{type(exc).__name__}: {exc}",
                    original_sql=sql,
                    optimized_sql="",
                )
            return None

    ordered = _has_deterministic_order(sql, dialect, orig_rows)

    try:
        opt_expr = optimize(sql, schema=schema, dialect=dialect)
        opt_sql = opt_expr.sql(dialect=dialect)
    except Exception as exc:
        b = (
            bisect_optimizer_rules(sql, schema, dialect, run_fn, orig_rows, ordered)
            if bisect
            else None
        )
        return DiffFinding(
            engine=engine,
            dialect=dialect,
            family=family,
            kind="optimize_exception",
            detail=f"{type(exc).__name__}: {exc}",
            original_sql=sql,
            optimized_sql="",
            culprit_rule=b.culprit_rule if b else None,
            pre_rule_sql=b.pre_rule_sql if b else "",
            post_rule_sql=b.post_rule_sql if b else "",
            original_rows=orig_rows,
        )

    try:
        opt_rows = run_fn(opt_sql)
    except Exception as exc:
        b = (
            bisect_optimizer_rules(sql, schema, dialect, run_fn, orig_rows, ordered)
            if bisect
            else None
        )
        return DiffFinding(
            engine=engine,
            dialect=dialect,
            family=family,
            kind="optimized_exec_error",
            detail=f"{type(exc).__name__}: {exc}",
            original_sql=sql,
            optimized_sql=opt_sql,
            culprit_rule=b.culprit_rule if b else None,
            pre_rule_sql=b.pre_rule_sql if b else "",
            post_rule_sql=b.post_rule_sql if b else "",
            original_rows=orig_rows,
        )

    if not results_equal(orig_rows, opt_rows, ordered=False):
        b = (
            bisect_optimizer_rules(sql, schema, dialect, run_fn, orig_rows, ordered=False)
            if bisect
            else None
        )
        return DiffFinding(
            engine=engine,
            dialect=dialect,
            family=family,
            kind="result_mismatch",
            detail="multiset mismatch between unoptimized and optimized results",
            original_sql=sql,
            optimized_sql=opt_sql,
            culprit_rule=b.culprit_rule if b else None,
            pre_rule_sql=b.pre_rule_sql if b else "",
            post_rule_sql=b.post_rule_sql if b else "",
            original_rows=orig_rows,
            optimized_rows=opt_rows,
        )

    if ordered and not results_equal(orig_rows, opt_rows, ordered=True):
        b = (
            bisect_optimizer_rules(sql, schema, dialect, run_fn, orig_rows, ordered=True)
            if bisect
            else None
        )
        return DiffFinding(
            engine=engine,
            dialect=dialect,
            family=family,
            kind="order_mismatch",
            detail="row order mismatch with deterministic top-level ORDER BY",
            original_sql=sql,
            optimized_sql=opt_sql,
            culprit_rule=b.culprit_rule if b else None,
            pre_rule_sql=b.pre_rule_sql if b else "",
            post_rule_sql=b.post_rule_sql if b else "",
            original_rows=orig_rows,
            optimized_rows=opt_rows,
        )

    return None


INDIVIDUAL_PASS_PIPELINES: tuple[tuple[str, tuple[Any, ...]], ...] = (
    ("qualify", (qualify,)),
    ("pushdown_projections", (qualify, pushdown_projections)),
    ("unnest_subqueries", (qualify, unnest_subqueries)),
    ("pushdown_predicates", (qualify, pushdown_predicates)),
    ("optimize_joins", (qualify, optimize_joins)),
    ("eliminate_subqueries", (qualify, eliminate_subqueries)),
    ("merge_subqueries", (qualify, merge_subqueries)),
    ("eliminate_joins", (qualify, eliminate_joins)),
    ("canonicalize", (qualify, annotate_types, canonicalize)),
    ("simplify_standalone", (simplify,)),
)


def check_individual_passes(
    sql: str,
    engine: str,
    dialect: str,
    schema: dict[str, object],
    run_fn: Callable[[str], list[tuple[Any, ...]]],
    orig_rows: list[tuple[Any, ...]],
    ordered: bool,
    family: str = "custom",
) -> list[DiffFinding]:
    """Verify individual optimizer passes (and aggressive simplify options) preserve semantics."""
    findings: list[DiffFinding] = []
    for pass_name, rules in INDIVIDUAL_PASS_PIPELINES:
        try:
            opt_sql = optimize(sql, schema=schema, dialect=dialect, rules=rules).sql(
                dialect=dialect
            )
        except Exception as exc:
            findings.append(
                DiffFinding(
                    engine=engine,
                    dialect=dialect,
                    family=family,
                    kind="optimize_exception",
                    detail=f"[pass={pass_name}] {type(exc).__name__}: {exc}",
                    original_sql=sql,
                    optimized_sql="",
                    culprit_rule=pass_name,
                    original_rows=orig_rows,
                )
            )
            continue
        try:
            opt_rows = run_fn(opt_sql)
        except Exception as exc:
            findings.append(
                DiffFinding(
                    engine=engine,
                    dialect=dialect,
                    family=family,
                    kind="optimized_exec_error",
                    detail=f"[pass={pass_name}] {type(exc).__name__}: {exc}",
                    original_sql=sql,
                    optimized_sql=opt_sql,
                    culprit_rule=pass_name,
                    original_rows=orig_rows,
                )
            )
            continue
        if not results_equal(orig_rows, opt_rows, ordered=False):
            findings.append(
                DiffFinding(
                    engine=engine,
                    dialect=dialect,
                    family=family,
                    kind="result_mismatch",
                    detail=f"[pass={pass_name}] multiset mismatch",
                    original_sql=sql,
                    optimized_sql=opt_sql,
                    culprit_rule=pass_name,
                    original_rows=orig_rows,
                    optimized_rows=opt_rows,
                )
            )
        elif ordered and not results_equal(orig_rows, opt_rows, ordered=True):
            findings.append(
                DiffFinding(
                    engine=engine,
                    dialect=dialect,
                    family=family,
                    kind="order_mismatch",
                    detail=f"[pass={pass_name}] order mismatch",
                    original_sql=sql,
                    optimized_sql=opt_sql,
                    culprit_rule=pass_name,
                    original_rows=orig_rows,
                    optimized_rows=opt_rows,
                )
            )

    # Also test standalone simplify with constant_propagation + coalesce_simplification
    simp_sql = ""
    try:
        parsed = sqlglot.parse_one(sql, read=dialect)
        simp_sql = simplify(
            parsed,
            constant_propagation=True,
            coalesce_simplification=True,
            dialect=dialect,
        ).sql(dialect=dialect)
        simp_rows = run_fn(simp_sql)
        if not results_equal(orig_rows, simp_rows, ordered=False):
            findings.append(
                DiffFinding(
                    engine=engine,
                    dialect=dialect,
                    family=family,
                    kind="result_mismatch",
                    detail="[pass=simplify(cp+coal)] multiset mismatch",
                    original_sql=sql,
                    optimized_sql=simp_sql,
                    culprit_rule="simplify(cp+coal)",
                    original_rows=orig_rows,
                    optimized_rows=simp_rows,
                )
            )
    except Exception as exc:
        findings.append(
            DiffFinding(
                engine=engine,
                dialect=dialect,
                family=family,
                kind="optimized_exec_error",
                detail=f"[pass=simplify(cp+coal)] {type(exc).__name__}: {exc}",
                original_sql=sql,
                optimized_sql=simp_sql,
                culprit_rule="simplify(cp+coal)",
                original_rows=orig_rows,
            )
        )

    return findings


def _is_unimplemented_executor_error(exc: BaseException) -> bool:
    for err in (exc, exc.__cause__):
        if err is None:
            continue
        if isinstance(err, NotImplementedError):
            return True
        if isinstance(err, NameError) and "is not defined" in str(err):
            return True
    return False


def check_executor_diff(
    sql: str,
    ref_engine: str,
    dialect: str,
    ref_run_fn: Callable[[str], list[tuple[Any, ...]]],
    executor_tables: dict[str, ExecutorTable],
    family: str = "executor",
    coerce_bool: bool = False,
    allow_ref_error: bool = True,
    allow_unimplemented: bool = True,
    precomputed_ref_rows: list[tuple[Any, ...]] | None = None,
) -> DiffFinding | None:
    if precomputed_ref_rows is not None:
        ref_rows = precomputed_ref_rows
    else:
        try:
            ref_rows = ref_run_fn(sql)
        except Exception as exc:
            if not allow_ref_error:
                return DiffFinding(
                    engine=f"executor_vs_{ref_engine}",
                    dialect=dialect,
                    family=family,
                    kind="ref_exec_error",
                    detail=f"{type(exc).__name__}: {exc}",
                    original_sql=sql,
                    optimized_sql="",
                )
            return None

    ordered = _has_deterministic_order(sql, dialect, ref_rows)

    try:
        exec_rows = run_sqlglot_executor(sql, executor_tables, dialect=dialect)
    except Exception as exc:
        # Skip known unimplemented functions/features in sqlglot.executor when allowed
        if allow_unimplemented and _is_unimplemented_executor_error(exc):
            return None
        return DiffFinding(
            engine=f"executor_vs_{ref_engine}",
            dialect=dialect,
            family=family,
            kind="executor_crash",
            detail=f"{type(exc).__name__}: {exc}",
            original_sql=sql,
            optimized_sql="",
            original_rows=ref_rows,
        )

    if not results_equal(ref_rows, exec_rows, ordered=False, coerce_bool=coerce_bool):
        # Diagnose whether the mismatch comes from optimizer(leave_tables_isolated=True) or executor
        opt_sql = ""
        culprit = "executor"
        try:
            opt_sql = optimize(
                sql, schema=EXECUTOR_OPT_SCHEMA, leave_tables_isolated=True, dialect=dialect
            ).sql(dialect=dialect)
            ref_opt_rows = ref_run_fn(opt_sql)
            if not results_equal(ref_rows, ref_opt_rows, ordered=False, coerce_bool=coerce_bool):
                culprit = "optimizer(leave_tables_isolated=True)"
        except Exception:
            culprit = "optimizer_or_executor"
        return DiffFinding(
            engine=f"executor_vs_{ref_engine}",
            dialect=dialect,
            family=family,
            kind="executor_mismatch",
            detail=f"multiset mismatch between {ref_engine} and sqlglot.executor",
            original_sql=sql,
            optimized_sql=opt_sql,
            culprit_rule=culprit,
            original_rows=ref_rows,
            optimized_rows=exec_rows,
        )

    if ordered and not results_equal(ref_rows, exec_rows, ordered=True, coerce_bool=coerce_bool):
        return DiffFinding(
            engine=f"executor_vs_{ref_engine}",
            dialect=dialect,
            family=family,
            kind="executor_order_mismatch",
            detail=f"order mismatch between {ref_engine} and sqlglot.executor",
            original_sql=sql,
            optimized_sql="",
            culprit_rule="executor",
            original_rows=ref_rows,
            optimized_rows=exec_rows,
        )

    return None


def minimize_opt_finding(
    finding: DiffFinding,
    schema: dict[str, object],
    run_fn: Callable[[str], list[tuple[Any, ...]]],
    max_steps: int = 120,
) -> DiffFinding:
    target_kind = finding.kind
    target_rule = finding.culprit_rule

    def _still_fails(cand: str) -> bool:
        res = check_optimizer_diff(
            cand,
            engine=finding.engine,
            dialect=finding.dialect,
            schema=schema,
            run_fn=run_fn,
            family=finding.family,
            bisect=target_rule is not None,
        )
        if res is None or res.kind != target_kind:
            return False
        if target_rule is not None and res.culprit_rule != target_rule:
            return False
        return True

    shrunk = minimize_sql(
        finding.original_sql,
        _still_fails,
        read=finding.dialect,
        write=finding.dialect,
        max_steps=max_steps,
    ).minimized_sql

    final = check_optimizer_diff(
        shrunk,
        engine=finding.engine,
        dialect=finding.dialect,
        schema=schema,
        run_fn=run_fn,
        family=finding.family,
        bisect=True,
    )
    return final or finding


def minimize_executor_finding(
    finding: DiffFinding,
    ref_engine: str,
    ref_run_fn: Callable[[str], list[tuple[Any, ...]]],
    executor_tables: dict[str, ExecutorTable],
    coerce_bool: bool = False,
    max_steps: int = 100,
) -> DiffFinding:
    target_kind = finding.kind

    def _still_fails(cand: str) -> bool:
        res = check_executor_diff(
            cand,
            ref_engine=ref_engine,
            dialect=finding.dialect,
            ref_run_fn=ref_run_fn,
            executor_tables=executor_tables,
            family=finding.family,
            coerce_bool=coerce_bool,
        )
        return res is not None and res.kind == target_kind

    shrunk = minimize_sql(
        finding.original_sql,
        _still_fails,
        read=finding.dialect,
        write=finding.dialect,
        max_steps=max_steps,
    ).minimized_sql

    final = check_executor_diff(
        shrunk,
        ref_engine=ref_engine,
        dialect=finding.dialect,
        ref_run_fn=ref_run_fn,
        executor_tables=executor_tables,
        family=finding.family,
        coerce_bool=coerce_bool,
    )
    return final or finding


# ---------------------------------------------------------------------------
# High-yield adversarial SQL query generator
# ---------------------------------------------------------------------------


class DeepOptimizerFuzzGenerator:
    """Generates diverse, valid, high-risk SQL targeting optimizer passes & executor."""

    def __init__(self, rng: random.Random, dialect: str) -> None:
        self.rng = rng
        self.dialect = dialect
        self.is_duckdb = dialect == "duckdb"

    def _int_col(self, alias: str, table: str) -> str:
        cols = {
            "t_main": ("id", "grp", "ival", "bval"),
            "t_dim": ("id", "grp"),
            "t_rel": ("id", "ref_id", "grp", "weight"),
            "t_empty": ("id", "ref_id", "grp", "weight"),
            "t_nulls": ("id", "ref_id", "grp", "weight"),
        }[table]
        return f"{alias}.{self.rng.choice(cols)}"

    def _str_col(self, alias: str, table: str) -> str:
        col = {
            "t_main": "sval",
            "t_dim": "code",
            "t_rel": "label",
            "t_empty": "label",
            "t_nulls": "label",
        }[table]
        return f"{alias}.{col}"

    def _bool_col(self, alias: str, table: str) -> str:
        col = "active" if table == "t_dim" else "flag"
        return f"{alias}.{col}"

    def _pred(self, alias: str, table: str, depth: int = 0, executor_safe: bool = False) -> str:
        col = self._int_col(alias, table)
        if depth >= 2:
            op = self.rng.choice(("=", "<>", ">", "<=", "IS NULL", "IS NOT NULL"))
            if op in {"IS NULL", "IS NOT NULL"}:
                return f"{col} {op}"
            return f"{col} {op} {self.rng.choice((-5, 0, 1, 2, 10))}"

        max_kind = 10 if executor_safe else 14
        kind = self.rng.randint(0, max_kind)
        if kind == 0:
            op = self.rng.choice(("=", "<>", ">", ">=", "<", "<="))
            return f"{col} {op} {self.rng.choice((-5, 0, 1, 2, 10))}"
        if kind == 1:
            return f"{col} IS NULL" if self.rng.random() < 0.5 else f"{col} IS NOT NULL"
        if kind == 2:
            neg = "NOT " if self.rng.random() < 0.5 else ""
            vals = self.rng.choice(("1, 2", "1, NULL", "0, -5, NULL", "NULL", "1, 1, 2"))
            return f"{col} {neg}IN ({vals})"
        if kind == 3:
            neg = "NOT " if self.rng.random() < 0.45 else ""
            lo, hi = self.rng.choice(((-5, 5), (0, 10), (1, 1), (10, 0)))
            return f"{col} {neg}BETWEEN {lo} AND {hi}"
        if kind == 4:
            sc = self._str_col(alias, table)
            return self.rng.choice(
                (
                    f"{sc} = ''",
                    f"{sc} = 'a'",
                    f"{sc} <> 'A'",
                    f"{sc} = '1.5'",
                    f"{sc} = ' 10 '",
                    f"{sc} IS NULL",
                    f"COALESCE({sc}, '') = ''",
                    f"{sc} LIKE 'a%'",
                )
            )
        if kind == 5:
            bc = self._bool_col(alias, table)
            if self.is_duckdb:
                return self.rng.choice(
                    (bc, f"NOT {bc}", f"{bc} IS TRUE", f"{bc} IS NOT FALSE", f"{bc} = FALSE")
                )
            return self.rng.choice((f"{bc} = 1", f"{bc} = 0", f"{bc} IS NULL", f"NOT ({bc} = 1)"))
        if kind == 6:
            return (
                f"CASE WHEN {col} IS NULL THEN 1 "
                f"WHEN {col} > 0 THEN 2 ELSE 0 END = {self.rng.choice((0, 1, 2))}"
            )
        if kind == 7:
            return (
                f"CASE {col} WHEN 1 THEN 10 WHEN NULL THEN 20 ELSE 0 END "
                f"{self.rng.choice(('=', '<>'))} {self.rng.choice((0, 10, 20))}"
            )
        if kind in {8, 9}:
            left = self._pred(alias, table, depth + 1, executor_safe=executor_safe)
            right = self._pred(alias, table, depth + 1, executor_safe=executor_safe)
            op = self.rng.choice(("AND", "OR"))
            return f"({left} {op} {right})"
        if kind == 10:
            inner = self._pred(alias, table, depth + 1, executor_safe=executor_safe)
            return f"NOT ({inner})"
        if kind == 11:
            # IS [NOT] DISTINCT FROM
            neg = "NOT " if self.rng.random() < 0.5 else ""
            rhs = self.rng.choice(("NULL", "0", "1", f"{alias}.grp"))
            return f"{col} IS {neg}DISTINCT FROM {rhs}"
        if kind == 12:
            # 3VL tautology/contradiction traps
            return self.rng.choice(
                (
                    f"({col} > 0 OR {col} <= 0)",
                    f"({col} = {col})",
                    f"({col} <> {col})",
                    f"({col} >= 1 AND {col} <= 1)",
                    f"({col} > 1 AND {col} < 1)",
                    f"NULLIF({col}, 0) IS NULL",
                )
            )
        if kind == 13:
            if table == "t_main":
                return self.rng.choice(
                    (
                        f"{alias}.fval = {alias}.decval",
                        f"{alias}.ival = {alias}.fval",
                        f"COALESCE({alias}.fval, 0.0) >= 0.0",
                    )
                )
            return f"COALESCE({col}, -1) >= 0"
        return self.rng.choice(("1 = 1", "1 = 0", f"{col} = NULL", f"NOT ({col} = NULL)"))

    # 1. Nested, shadowed, and column-aliased CTEs
    def gen_shadowed_and_aliased_ctes(self) -> str:
        variant = self.rng.randint(0, 4)
        p1 = self._pred("t_main", "t_main", 1)
        p2 = self._pred("t_dim", "t_dim", 1)
        if variant == 0:
            # Shadowed nested CTE name `a` inside CTE `b`
            return (
                f"WITH a AS (SELECT id, grp, ival AS v FROM t_main WHERE {p1}), "
                f"b AS (WITH a AS (SELECT id, grp, CAST(score AS INT) AS v FROM t_dim WHERE {p2}) "
                f"SELECT a.id, a.grp, a.v + 1 AS v2 FROM a) "
                f"SELECT a.id, a.v, b.v2 FROM a LEFT JOIN b ON a.id = b.id "
                f"WHERE b.v2 IS NULL OR a.v >= 0"
            )
        if variant == 1:
            # CTE with explicit column alias list + swapped column names
            return (
                f"WITH c(grp, id, extra) AS (SELECT id, grp, COALESCE(ival, -1) FROM t_main WHERE {p1}), "
                f"d(id, grp, s) AS (SELECT id, grp, SUM(extra) FROM c GROUP BY id, grp) "
                f"SELECT c.id, c.grp, d.s FROM c LEFT JOIN d ON c.id = d.id AND c.grp = d.grp"
            )
        if variant == 2:
            # CTE shadowing a physical base table name (`t_dim`)
            return (
                f"WITH t_dim AS (SELECT id, grp, ival AS score FROM t_main WHERE {p1}), "
                f"u AS (SELECT id, MAX(score) AS ms FROM t_dim GROUP BY id) "
                f"SELECT t_dim.id, u.ms FROM t_dim LEFT JOIN u ON t_dim.id = u.id"
            )
        if variant == 3:
            # Single-ref vs multi-ref CTE with ORDER BY / LIMIT / DISTINCT
            mod = self.rng.choice(("DISTINCT ", ""))
            lim = (
                " ORDER BY id ASC, grp ASC, ival ASC, sval ASC LIMIT 5"
                if self.rng.random() < 0.5
                else ""
            )
            return (
                f"WITH unused AS (SELECT id FROM t_empty), "
                f"base(x, y, z) AS (SELECT {mod}id, grp, ival FROM t_main WHERE {p1}{lim}) "
                f"SELECT b1.x, b2.y, b1.z FROM base AS b1 LEFT JOIN base AS b2 ON b1.x = b2.y "
                f"WHERE b1.z IS NOT NULL OR b2.y IS NULL"
            )
        # CTE referenced inside correlated subquery AND outer query
        return (
            f"WITH cte AS (SELECT id, grp, score FROM t_dim WHERE {p2}) "
            f"SELECT a.id, a.ival FROM t_main AS a "
            f"WHERE EXISTS (SELECT 1 FROM cte WHERE cte.id = a.id) "
            f"OR a.grp IN (SELECT cte.grp FROM cte WHERE cte.score > 0)"
        )

    # 2. Correlated, multi-level, and quantified subqueries
    def gen_correlated_and_quantified_subqueries(self) -> str:
        variant = self.rng.randint(0, 7)
        sub_tbl = self.rng.choice(("t_dim", "t_rel", "t_empty", "t_nulls"))
        p_outer = self._pred("a", "t_main", 1)
        p_inner = self._pred("b", sub_tbl, 1)

        if variant == 0:
            # Correlated scalar aggregate in SELECT + WHERE (classic COUNT bug!)
            agg = self.rng.choice(
                ("COUNT(*)", "COUNT(b.id)", "COALESCE(SUM(b.id), 0)", "MAX(b.id)", "MIN(b.grp)")
            )
            op = self.rng.choice(("=", ">", ">=", "<="))
            rhs = self.rng.choice(("0", "1", "a.grp"))
            return (
                f"SELECT a.id, a.ival, (SELECT {agg} FROM {sub_tbl} AS b WHERE b.id = a.id) AS sc "
                f"FROM t_main AS a "
                f"WHERE (SELECT {agg} FROM {sub_tbl} AS b WHERE b.grp = a.grp) {op} {rhs}"
            )
        if variant == 1:
            # Multi-level correlated EXISTS / NOT EXISTS with alias reuse
            neg1 = "NOT " if self.rng.random() < 0.5 else ""
            neg2 = "NOT " if self.rng.random() < 0.5 else ""
            return (
                f"SELECT a.id, a.grp FROM t_main AS a "
                f"WHERE {neg1}EXISTS ("
                f"  SELECT 1 FROM t_dim AS b WHERE b.grp = a.grp AND {neg2}EXISTS ("
                f"    SELECT 1 FROM t_rel AS c WHERE c.ref_id = a.id AND c.grp = b.grp"
                f"  )"
                f")"
            )
        if variant == 2 and self.is_duckdb:
            # Quantified ANY / ALL with NULLs & empty subqueries
            op = self.rng.choice(("=", "<>", ">", ">=", "<", "<="))
            quant = self.rng.choice(("ANY", "ALL"))
            comb = self.rng.choice(("AND", "OR"))
            corr = " AND b.grp = a.grp" if self.rng.random() < 0.4 else ""
            return (
                f"SELECT a.id, a.grp, a.ival FROM t_main AS a "
                f"WHERE ({p_outer}) {comb} (a.id {op} {quant} ("
                f"  SELECT b.id FROM {sub_tbl} AS b WHERE {p_inner}{corr}"
                f"))"
            )
        if variant == 3:
            # IN / NOT IN inside JOIN ON or CASE WHEN or OR
            neg = "NOT " if self.rng.random() < 0.5 else ""
            mode = self.rng.randint(0, 2)
            if mode == 0:
                return (
                    f"SELECT a.id, b.id AS bid FROM t_main AS a "
                    f"LEFT JOIN t_dim AS b ON a.id = b.id "
                    f"AND b.grp {neg}IN (SELECT c.grp FROM {sub_tbl} AS c WHERE {self._pred('c', sub_tbl, 1)})"
                )
            if mode == 1:
                return (
                    f"SELECT a.id, CASE WHEN a.id {neg}IN (SELECT b.id FROM {sub_tbl} AS b WHERE {p_inner}) "
                    f"THEN 1 ELSE 0 END AS hit FROM t_main AS a"
                )
            return (
                f"SELECT a.id, a.ival FROM t_main AS a "
                f"WHERE a.id {neg}IN (SELECT b.id FROM {sub_tbl} AS b WHERE {p_inner} GROUP BY b.id HAVING COUNT(*) >= 1) "
                f"OR a.ival IS NULL"
            )
        if variant == 4:
            # Outer GROUP BY / ungrouped aggregate with post-aggregation subquery
            if self.rng.random() < 0.5:
                return (
                    f"SELECT a.grp, COUNT(*) AS cnt, "
                    f"(SELECT MAX(b.score) FROM t_dim AS b WHERE b.grp = a.grp) AS mx "
                    f"FROM t_main AS a WHERE {p_outer} GROUP BY a.grp "
                    f"HAVING (SELECT COUNT(*) FROM {sub_tbl} AS b WHERE b.grp = a.grp) >= 0"
                )
            return (
                f"SELECT COUNT(*) AS cnt, "
                f"(SELECT COALESCE(MAX(b.id), -1) FROM {sub_tbl} AS b WHERE {p_inner}) AS mx "
                f"FROM t_empty AS e"
            )
        if variant == 5:
            # Correlated subquery with outer alias shadowed inside inner query
            return (
                f"SELECT a.id, a.ival FROM t_main AS a "
                f"WHERE EXISTS ("
                f"  SELECT 1 FROM (SELECT id, grp FROM t_dim) AS a WHERE a.id IS NOT NULL"
                f") AND a.id IN (SELECT b.id FROM {sub_tbl} AS b WHERE b.grp = a.grp)"
            )
        if variant == 6:
            # Subquery with SET OPERATION inside IN / EXISTS
            neg = "NOT " if self.rng.random() < 0.5 else ""
            setop = self.rng.choice(("UNION", "UNION ALL", "INTERSECT", "EXCEPT"))
            return (
                f"SELECT a.id, a.grp FROM t_main AS a "
                f"WHERE a.id {neg}IN ("
                f"  SELECT b.id FROM t_dim AS b WHERE {self._pred('b', 't_dim', 1)} "
                f"  {setop} SELECT c.ref_id FROM {sub_tbl} AS c WHERE {self._pred('c', sub_tbl, 1)}"
                f")"
            )
        # Scalar subquery with ORDER BY + LIMIT 1
        return (
            f"SELECT a.id, "
            f"(SELECT b.score FROM t_dim AS b WHERE b.grp = a.grp "
            f" ORDER BY b.id ASC, b.score ASC, b.code ASC LIMIT 1) AS top_score "
            f"FROM t_main AS a WHERE {p_outer}"
        )

    # 3. LATERAL derived tables & UNNEST / RANGE TVFs (DuckDB)
    def gen_lateral_and_tvf_duckdb(self) -> str:
        variant = self.rng.randint(0, 4)
        p_main = self._pred("a", "t_main", 1)
        if variant == 0:
            join_kw = self.rng.choice(("CROSS JOIN", "LEFT JOIN"))
            on_cl = " ON TRUE" if join_kw == "LEFT JOIN" else ""
            return (
                f"SELECT a.id, lat.x, lat.y "
                f"FROM t_main AS a {join_kw} LATERAL ("
                f"  SELECT b.id, COALESCE(b.score, 0.0) + COALESCE(a.ival, 0) "
                f"  FROM t_dim AS b WHERE b.grp = a.grp "
                f"  ORDER BY b.id ASC NULLS LAST, b.score ASC NULLS LAST, b.code ASC NULLS LAST LIMIT 2"
                f") AS lat(x, y){on_cl} WHERE {p_main}"
            )
        if variant == 1:
            # Comma LATERAL with aggregate inside LATERAL
            return (
                "SELECT a.id, a.grp, lat.cnt, lat.mx "
                "FROM t_main AS a, LATERAL ("
                "  SELECT COUNT(*) AS cnt, MAX(b.score) AS mx FROM t_dim AS b WHERE b.id = a.id"
                ") AS lat WHERE lat.cnt >= 0"
            )
        if variant == 2:
            # UNNEST + LEFT JOIN + STRUCT field access + WHERE
            join_kw = self.rng.choice(("CROSS JOIN", "LEFT JOIN"))
            on_cl = " ON TRUE" if join_kw == "LEFT JOIN" else ""
            return (
                f"SELECT n.id, n.st.a AS sa, n.st.b AS sb, u.elem, d.code "
                f"FROM t_nested AS n {join_kw} UNNEST(n.arr) AS u(elem){on_cl} "
                f"LEFT JOIN t_dim AS d ON u.elem = d.id "
                f"WHERE u.elem IS NULL OR u.elem >= 0"
            )
        if variant == 3:
            # RANGE TVF with column alias list + JOIN + outer projection pruning
            return (
                f"SELECT a.id, r.k, d.score "
                f"FROM t_main AS a "
                f"INNER JOIN RANGE(1, 4) AS r(k) ON a.id = r.k "
                f"LEFT JOIN t_dim AS d ON d.id = r.k "
                f"WHERE {p_main}"
            )
        # Derived table wrapping LATERAL UNNEST with outer WHERE pushdown test
        return (
            "SELECT sub.id, sub.elem FROM ("
            "  SELECT n.id, u.elem FROM t_nested AS n, UNNEST(n.arr) AS u(elem)"
            ") AS sub WHERE sub.elem IS NOT NULL AND sub.id >= 1"
        )

    # 4. QUALIFY, multiple windows, named WINDOW, DISTINCT ON (DuckDB)
    def gen_qualify_window_distinct_on_duckdb(self) -> str:
        variant = self.rng.randint(0, 3)
        p = self._pred("a", "t_main", 1)
        det_ord = (
            "a.id ASC NULLS LAST, a.ival ASC NULLS LAST, "
            "a.fval ASC NULLS LAST, a.sval ASC NULLS LAST"
        )
        if variant == 0:
            # Named WINDOW + multiple window funcs + QUALIFY
            return (
                f"SELECT a.id, a.grp, a.ival, "
                f"ROW_NUMBER() OVER w AS rn, SUM(a.ival) OVER (PARTITION BY a.grp) AS gsum "
                f"FROM t_main AS a WHERE {p} "
                f"WINDOW w AS (PARTITION BY a.grp ORDER BY {det_ord}) "
                f"QUALIFY rn <= {self.rng.choice((1, 2))} AND (gsum IS NULL OR gsum >= -10)"
            )
        if variant == 1:
            # Derived table with QUALIFY + outer WHERE (predicate pushdown trap!)
            return (
                f"SELECT sub.id, sub.grp, sub.rn FROM ("
                f"  SELECT a.id, a.grp, a.ival, "
                f"  ROW_NUMBER() OVER (PARTITION BY a.grp ORDER BY {det_ord}) AS rn "
                f"  FROM t_main AS a QUALIFY rn <= 2"
                f") AS sub WHERE sub.grp = 1 OR sub.ival > 0"
            )
        if variant == 2:
            # DISTINCT ON + outer derived table WHERE & JOIN (pushdown / merge trap!)
            return (
                f"SELECT d.grp, d.id, d.ival, b.code FROM ("
                f"  SELECT DISTINCT ON (a.grp) a.grp, a.id, a.ival "
                f"  FROM t_main AS a WHERE {p} "
                f"  ORDER BY a.grp ASC NULLS LAST, {det_ord}"
                f") AS d LEFT JOIN t_dim AS b ON d.id = b.id "
                f"WHERE d.ival IS NULL OR d.ival >= 0"
            )
        # Window inside CTE + QUALIFY referencing inline window (not in SELECT list!)
        return (
            f"WITH w AS ("
            f"  SELECT a.id, a.grp, a.ival FROM t_main AS a "
            f"  QUALIFY ROW_NUMBER() OVER (PARTITION BY a.grp ORDER BY {det_ord}) = 1"
            f") SELECT w.id, w.grp, w.ival FROM w WHERE w.id IS NOT NULL OR w.grp IS NULL"
        )

    # 5. Complex join topologies
    def gen_complex_join_topologies(self) -> str:
        variant = self.rng.randint(0, 5)
        p_a = self._pred("a", "t_main", 1)
        p_b = self._pred("b", "t_dim", 1)
        p_c = self._pred("c", "t_rel", 1)

        if variant == 0:
            # Mixed comma join + explicit LEFT JOIN (tighter precedence!)
            return (
                f"SELECT a.id, b.id AS bid, c.weight "
                f"FROM t_main AS a, t_dim AS b "
                f"LEFT JOIN t_rel AS c ON b.id = c.ref_id AND {p_c} "
                f"WHERE a.grp = b.grp AND ({p_a})"
            )
        if variant == 1:
            # Parenthesized nested join
            outer_side = self.rng.choice(("LEFT JOIN", "INNER JOIN"))
            inner_side = self.rng.choice(("INNER JOIN", "LEFT JOIN"))
            return (
                f"SELECT a.id, b.code, c.weight "
                f"FROM t_main AS a {outer_side} "
                f"(t_dim AS b {inner_side} t_rel AS c ON b.id = c.ref_id) "
                f"ON a.id = b.id WHERE {p_a} OR c.weight IS NULL"
            )
        if variant == 2 and self.is_duckdb:
            # SEMI / ANTI joins combined with LEFT / INNER joins
            sa = self.rng.choice(("SEMI JOIN", "ANTI JOIN"))
            on_cond = self.rng.choice(
                ("a.id = b.id", f"a.grp = b.grp AND {p_b}", "a.id = b.id OR a.grp = b.grp")
            )
            return (
                f"SELECT a.id, a.grp, c.weight "
                f"FROM t_main AS a {sa} t_dim AS b ON {on_cond} "
                f"LEFT JOIN t_rel AS c ON a.id = c.ref_id "
                f"WHERE {p_a}"
            )
        if variant == 3:
            # USING and NATURAL joins
            if self.rng.random() < 0.5:
                side = self.rng.choice(("INNER JOIN", "LEFT JOIN", "FULL OUTER JOIN"))
                cols = self.rng.choice(("id", "id, grp"))
                return (
                    f"SELECT id, grp, a.ival, b.score "
                    f"FROM t_main AS a {side} t_dim AS b USING ({cols}) "
                    f"WHERE a.ival IS NOT NULL OR b.score IS NOT NULL"
                )
            side = self.rng.choice(("NATURAL JOIN", "NATURAL LEFT JOIN"))
            return (
                f"SELECT id, grp, ival, score "
                f"FROM t_main {side} t_dim WHERE id IS NOT NULL OR grp IS NULL"
            )
        if variant == 4:
            # CROSS JOIN + later multi-table ON predicate (targets optimize_joins reordering!)
            return (
                f"SELECT a.id, b.id AS bid, c.id AS cid "
                f"FROM t_main AS a "
                f"CROSS JOIN t_dim AS b "
                f"INNER JOIN t_rel AS c ON a.id = c.ref_id AND b.grp = c.grp AND {p_c} "
                f"WHERE {p_a} AND {p_b}"
            )
        # Non-equi / OR / IS NOT DISTINCT FROM / cross-type ON conditions
        on_expr = self.rng.choice(
            (
                "a.id < b.id AND a.grp = b.grp",
                "a.id = b.id OR (a.grp = b.grp AND b.score > 0)",
                "a.id IS NOT DISTINCT FROM b.id",
                "COALESCE(a.id, -1) = COALESCE(b.id, -1)",
                "a.fval = b.dec_score",
            )
        )
        side = self.rng.choice(("LEFT JOIN", "RIGHT JOIN", "FULL OUTER JOIN", "INNER JOIN"))
        return (
            f"SELECT a.id, b.id AS bid, a.ival, b.score "
            f"FROM t_main AS a {side} t_dim AS b ON {on_expr} "
            f"WHERE {p_a} OR b.score IS NULL"
        )

    # 6. eliminate_joins semantic traps
    def gen_eliminate_joins_traps(self) -> str:
        variant = self.rng.randint(0, 6)
        p_a = self._pred("a", "t_main", 1)
        if variant == 0:
            # Cross-type LEFT JOIN on DISTINCT subquery (VARCHAR vs DOUBLE/INT/DECIMAL!)
            if self.is_duckdb:
                on_expr = self.rng.choice(
                    (
                        "a.ival = u.score",
                        "a.fval = u.dec_score",
                        "a.decval = u.score",
                        "CAST(a.ival AS DOUBLE) = u.score",
                    )
                )
            else:
                on_expr = self.rng.choice(("a.ival = u.score", "a.sval = u.code", "a.id = u.id"))
            return (
                f"SELECT a.id, a.ival FROM t_main AS a "
                f"LEFT JOIN (SELECT DISTINCT id, score, dec_score, code FROM t_dim) AS u "
                f"ON {on_expr} WHERE {p_a}"
            )
        if variant == 1:
            # Partial key match on DISTINCT (MUST NOT eliminate: (id, grp) unique != id unique)
            return (
                "SELECT a.id, a.grp FROM t_main AS a "
                "LEFT JOIN (SELECT DISTINCT id, grp FROM t_dim) AS u ON a.id = u.id"
            )
        if variant == 2:
            # CROSS JOIN with 0-row vs 1-row aggregate/LIMIT subquery
            sub = self.rng.choice(
                (
                    "SELECT COUNT(*) AS c FROM t_empty",
                    "SELECT COUNT(*) AS c FROM t_empty HAVING COUNT(*) > 0",
                    "SELECT id FROM t_empty LIMIT 1",
                    "SELECT id FROM t_dim ORDER BY id LIMIT 1",
                    "SELECT COUNT(*) AS c FROM t_dim GROUP BY grp",
                )
            )
            return f"SELECT a.id, a.ival FROM t_main AS a CROSS JOIN ({sub}) AS u WHERE {p_a}"
        if variant == 3:
            # LEFT JOIN on GROUP BY with HAVING or IS NOT DISTINCT FROM
            on_op = self.rng.choice(("=", "IS NOT DISTINCT FROM", "<="))
            return (
                f"SELECT a.id, a.ival FROM t_main AS a "
                f"LEFT JOIN (SELECT grp FROM t_dim GROUP BY grp HAVING COUNT(*) >= 1) AS u "
                f"ON a.grp {on_op} u.grp WHERE {p_a}"
            )
        if variant == 4:
            # LEFT JOIN on UNION vs UNION ALL
            uop = self.rng.choice(("UNION", "UNION ALL"))
            return (
                f"SELECT a.id, a.ival FROM t_main AS a "
                f"LEFT JOIN (SELECT id FROM t_dim {uop} SELECT ref_id AS id FROM t_rel) AS u "
                f"ON a.id = u.id"
            )
        if variant == 5:
            # Unused LEFT JOIN followed by USING / NATURAL join
            return (
                "SELECT a.id, c.weight FROM t_main AS a "
                "LEFT JOIN (SELECT DISTINCT id FROM t_dim) AS u ON a.id = u.id "
                "INNER JOIN t_rel AS c USING (id)"
            )
        # Unused LEFT JOIN with OR in ON condition
        return (
            "SELECT a.id, a.ival FROM t_main AS a "
            "LEFT JOIN (SELECT DISTINCT id FROM t_dim) AS u "
            "ON a.id = u.id OR u.id IS NULL"
        )

    # 7. 3VL NULL, De Morgan, constant propagation, simplify traps
    def gen_3vl_and_simplify_traps(self) -> str:
        variant = self.rng.randint(0, 4)
        tbl = self.rng.choice(("t_main", "t_dim", "t_nulls", "t_empty"))
        c1 = self._int_col("a", tbl)
        c2 = self._int_col("a", tbl)
        p1 = self._pred("a", tbl, 0)
        p2 = self._pred("a", tbl, 1)

        if variant == 0:
            # Constant propagation & equality transitivity with NULLs
            return (
                f"SELECT a.id, {c1} AS v1, {c2} AS v2 FROM {tbl} AS a "
                f"WHERE ({c1} = {c2} AND {c1} = 1) "
                f"OR ({c1} = {c2} AND {c2} IS NULL) "
                f"OR NOT ({p1})"
            )
        if variant == 1:
            # Range contradictions & subsumptions + NOT BETWEEN + NULL bounds
            return (
                f"SELECT a.id, {c1} AS v FROM {tbl} AS a "
                f"WHERE (({c1} >= 0 AND {c1} <= 0) OR ({c1} > 1 AND {c1} < 1)) "
                f"OR ({c1} NOT BETWEEN {c2} AND 10) "
                f"OR ({c1} BETWEEN NULL AND 5)"
            )
        if variant == 2:
            # Absorption, distributivity, simple CASE with NULL, NULLIF, COALESCE
            return (
                f"SELECT a.id, "
                f"CASE {c1} WHEN NULL THEN -1 WHEN 0 THEN 0 WHEN 1 THEN 1 ELSE 2 END AS scase, "
                f"NULLIF(COALESCE({c1}, 0), 0) AS nco "
                f"FROM {tbl} AS a "
                f"WHERE (({p1}) AND ({p2})) OR ({p1})"
            )
        if variant == 3:
            # IN / NOT IN with expressions, column references, and NULL
            neg = self.rng.choice(("", "NOT "))
            return (
                f"SELECT a.id FROM {tbl} AS a "
                f"WHERE {c1} {neg}IN ({c2}, 1, NULL) "
                f"AND ({c1} IS DISTINCT FROM {c2} OR {c1} IS NOT DISTINCT FROM NULL)"
            )
        # Boolean expressions in SELECT projection (3VL value preservation, not just WHERE!)
        if self.is_duckdb:
            return (
                f"SELECT a.id, "
                f"({p1}) AS b1, "
                f"NOT ({p1}) AS b2, "
                f"(({p1}) AND ({p2})) AS b3, "
                f"(({p1}) OR ({p2})) AS b4 "
                f"FROM {tbl} AS a"
            )
        return (
            f"SELECT a.id, "
            f"CASE WHEN ({p1}) THEN 1 WHEN NOT ({p1}) THEN 0 ELSE -1 END AS tri "
            f"FROM {tbl} AS a"
        )

    # 8. Type casts, numeric/decimal/date/timestamp/string canonicalization traps
    def gen_type_cast_and_canonicalize_traps(self) -> str:
        variant = self.rng.randint(0, 5)
        if variant == 0 and self.is_duckdb:
            # DATE / TIMESTAMP comparisons with string literals, BETWEEN, EXTRACT, INTERVAL
            return self.rng.choice(
                (
                    "SELECT a.id, a.dt, a.ts FROM t_main AS a "
                    "WHERE a.dt BETWEEN '2024-01-01' AND '2024-06-30' "
                    "OR a.ts >= '2024-01-15 00:00:00'",
                    "SELECT a.id, DATE_TRUNC('month', a.ts) AS m, EXTRACT(YEAR FROM a.dt) AS yr "
                    "FROM t_main AS a WHERE a.dt + INTERVAL 15 DAY >= DATE '2024-01-16'",
                    "SELECT a.id, DATE_DIFF('day', a.dt, DATE '2024-12-31') AS dd, "
                    "CAST(a.dt AS TIMESTAMP) AS dt_ts FROM t_main AS a "
                    "WHERE a.dt = '2024-01-15' OR a.dt IS NULL",
                    "SELECT a.id, a.dt FROM t_main AS a "
                    "WHERE a.dt = CAST('2024-01-15' AS DATE) OR a.ts = TIMESTAMP '2024-01-15 12:30:00'",
                )
            )
        if variant == 1:
            # Redundant & nested casts + positional ORDER BY literal trap!
            if self.is_duckdb:
                return (
                    "SELECT a.id, CAST(a.id AS INT) AS c1, CAST(CAST(a.fval AS INT) AS DOUBLE) AS c2, "
                    "CAST(a.decval AS DECIMAL(10, 2)) AS c3, CAST(a.sval AS VARCHAR) AS c4 "
                    "FROM t_main AS a "
                    "ORDER BY CAST(1 AS INT), a.id ASC NULLS LAST, a.ival ASC NULLS LAST, a.sval ASC NULLS LAST, a.fval ASC NULLS LAST"
                )
            return (
                "SELECT a.id, CAST(a.id AS INT) AS c1, CAST(CAST(a.fval AS INT) AS REAL) AS c2, "
                "CAST(a.sval AS TEXT) AS c3 "
                "FROM t_main AS a "
                "ORDER BY a.id + 0, a.ival, a.fval, a.sval"
            )
        if variant == 2:
            # Numeric / DECIMAL / DOUBLE division, modulo, rounding, arithmetic folding
            return (
                "SELECT a.id, "
                "a.ival + 0 AS a0, a.ival * 1 AS m1, a.ival * 0 AS m0, "
                "a.fval + a.decval AS fd, "
                "CASE WHEN a.ival <> 0 THEN a.fval / a.ival ELSE NULL END AS q, "
                "a.decval * 2 - a.decval AS d2 "
                "FROM t_main AS a WHERE a.fval + 0.0 >= -5.0 OR a.ival IS NULL"
            )
        if variant == 3:
            # String concatenation, NULL propagation, case sensitivity, LIKE, SUBSTRING
            if self.is_duckdb:
                return (
                    "SELECT a.id, a.sval || '_' || COALESCE(b.code, '') AS c1, "
                    "CONCAT(a.sval, b.code) AS c2, "
                    "LENGTH(a.sval) AS l1, LOWER(a.sval) AS lw "
                    "FROM t_main AS a LEFT JOIN t_dim AS b ON a.id = b.id "
                    "WHERE a.sval <> 'A' OR a.sval IS NULL"
                )
            return (
                "SELECT a.id, a.sval || '_' || COALESCE(b.code, '') AS c1, "
                "LENGTH(a.sval) AS l1, LOWER(a.sval) AS lw "
                "FROM t_main AS a LEFT JOIN t_dim AS b ON a.id = b.id "
                "WHERE a.sval <> 'A' OR a.sval IS NULL"
            )
        if variant == 4:
            # Boolean/int predicate coercion in WHERE / HAVING / CASE / ON
            if self.is_duckdb:
                return (
                    "SELECT a.id, a.flag, CASE WHEN a.flag THEN 1 ELSE 0 END AS fi "
                    "FROM t_main AS a LEFT JOIN t_dim AS b ON a.id = b.id AND b.active "
                    "WHERE a.flag OR NOT b.active"
                )
            return (
                "SELECT a.id, a.flag, CASE WHEN a.flag THEN 1 ELSE 0 END AS fi "
                "FROM t_main AS a LEFT JOIN t_dim AS b ON a.id = b.id AND b.active "
                "WHERE a.flag OR (NOT a.ival)"
            )
        # SQLite dynamic typing vs DuckDB strict typing: string + numeric casts
        if self.is_duckdb:
            return (
                "SELECT a.id, TRY_CAST(a.sval AS DOUBLE) AS tc, "
                "COALESCE(TRY_CAST(a.sval AS INT), a.ival) AS ti "
                "FROM t_main AS a WHERE TRY_CAST(a.sval AS DOUBLE) IS NOT NULL OR a.ival > 0"
            )
        return (
            "SELECT a.id, a.sval + 1 AS sp1, CAST(a.sval AS REAL) AS sr, a.ival + 0.5 AS ip "
            "FROM t_main AS a WHERE a.sval = '0' OR a.ival >= 0"
        )

    # 9. merge_subqueries semantic traps (LEFT JOIN NULL propagation, alias swap, ORDER BY)
    def gen_merge_subqueries_traps(self) -> str:
        variant = self.rng.randint(0, 4)
        p_a = self._pred("a", "t_main", 1)
        p_b = self._pred("b", "t_dim", 1)
        if variant == 0:
            # Non-NULL-propagating expressions on nullable side of LEFT/RIGHT/FULL JOIN!
            side = self.rng.choice(("LEFT JOIN", "RIGHT JOIN", "FULL OUTER JOIN"))
            expr = self.rng.choice(
                (
                    "COALESCE(b.score, 0.0)",
                    "CASE WHEN b.id IS NULL THEN -1 ELSE 1 END",
                    "1",
                    "b.score IS NULL",
                    "COALESCE(b.code, 'missing') || '!'",
                    "CASE b.id WHEN 1 THEN 10 ELSE 20 END",
                    "CONCAT(b.code, 'x')" if self.is_duckdb else "IFNULL(b.code, 'x')",
                )
            )
            return (
                f"SELECT a.id, sub.id AS sid, sub.v FROM t_main AS a "
                f"{side} (SELECT b.id, {expr} AS v FROM t_dim AS b WHERE {p_b}) AS sub "
                f"ON a.id = sub.id WHERE {p_a} OR sub.v IS NULL"
            )
        if variant == 1:
            # Column swap across 2 nested derived tables + outer WHERE & ORDER BY
            return (
                f"SELECT o.id, o.grp, o.val FROM ("
                f"  SELECT m.grp AS id, m.id AS grp, m.val + 1 AS val FROM ("
                f"    SELECT a.id, a.grp, COALESCE(a.ival, 0) AS val FROM t_main AS a WHERE {p_a}"
                f"  ) AS m WHERE m.val >= 0"
                f") AS o WHERE o.id = 1 OR o.grp = 1"
            )
        if variant == 2:
            # Inner ORDER BY + outer LIMIT / outer ORDER BY / positional ORDER BY
            return (
                f"SELECT sub.id, sub.grp, sub.ival FROM ("
                f"  SELECT a.id, a.grp, a.ival FROM t_main AS a WHERE {p_a} "
                f"  ORDER BY a.id DESC, a.grp DESC, a.ival DESC"
                f") AS sub LIMIT 4"
            )
        if variant == 3:
            # Alias collision between inner and outer scope (both use `t_dim`)
            return (
                "SELECT t_dim.id, sub.score, sub.s2 "
                "FROM t_dim "
                "LEFT JOIN ("
                "  SELECT t_dim.id, t_dim.score, t_dim.score * 2 AS s2 FROM t_dim WHERE t_dim.score >= 0"
                ") AS sub ON t_dim.id = sub.id"
            )
        # Derived table referenced multiple times in outer expressions (CopyBudget / precedence)
        return (
            f"SELECT d.x + d.y AS s1, d.x * d.y AS p1, "
            f"CASE WHEN d.x > 0 THEN d.x - d.y ELSE d.y END AS c1 "
            f"FROM ("
            f"  SELECT a.ival + 1 AS x, COALESCE(a.grp, 0) - 1 AS y "
            f"  FROM t_main AS a WHERE {p_a}"
            f") AS d WHERE d.x > 0 OR d.y <= 0"
        )

    # 10. GROUP BY / HAVING / FILTER / ROLLUP / GROUP BY ALL traps
    def gen_group_by_having_agg_traps(self) -> str:
        variant = self.rng.randint(0, 5)
        p = self._pred("a", "t_main", 1)
        if variant == 0:
            # GROUP BY / HAVING with alias shadowing base column!
            return (
                f"SELECT a.grp + 1 AS grp, COUNT(*) AS cnt, SUM(a.ival) AS s "
                f"FROM t_main AS a WHERE {p} "
                f"GROUP BY a.grp + 1 "
                f"HAVING COUNT(*) >= 1 AND (SUM(a.ival) IS NULL OR SUM(a.ival) >= -10)"
            )
        if variant == 1:
            # GROUP BY ordinal inside derived table + outer projection pruning!
            return (
                f"SELECT g.cnt FROM ("
                f"  SELECT a.grp, a.flag, COUNT(*) AS cnt, SUM(a.ival) AS s "
                f"  FROM t_main AS a WHERE {p} GROUP BY 1, 2 HAVING COUNT(*) >= 1"
                f") AS g WHERE g.cnt >= 1"
            )
        if variant == 2 and self.is_duckdb:
            # GROUP BY ALL inside derived table + outer WHERE & projection pruning
            return (
                f"SELECT g.grp, g.cnt FROM ("
                f"  SELECT a.grp, a.flag, COUNT(*) AS cnt, SUM(a.ival) AS s "
                f"  FROM t_main AS a WHERE {p} GROUP BY ALL"
                f") AS g WHERE g.grp IS NOT NULL"
            )
        if variant == 3:
            # Aggregate FILTER (WHERE ...) (supported in both SQLite and DuckDB!)
            return (
                f"SELECT a.grp, "
                f"COUNT(*) FILTER (WHERE a.ival > 0) AS pos_cnt, "
                f"SUM(a.ival) FILTER (WHERE a.sval IS NOT NULL) AS non_null_sum, "
                f"COUNT(DISTINCT a.id) AS did "
                f"FROM t_main AS a WHERE {p} "
                f"GROUP BY a.grp HAVING COUNT(*) FILTER (WHERE a.ival > 0) >= 0"
            )
        if variant == 4 and self.is_duckdb:
            # ROLLUP / CUBE / GROUPING SETS wrapped in derived table with outer WHERE!
            mode = self.rng.choice(
                (
                    "ROLLUP(a.grp, a.flag)",
                    "CUBE(a.grp, a.flag)",
                    "GROUPING SETS ((a.grp, a.flag), (a.grp), ())",
                )
            )
            return (
                f"SELECT r.grp, r.flag, r.cnt, r.s FROM ("
                f"  SELECT a.grp, a.flag, COUNT(*) AS cnt, SUM(a.ival) AS s "
                f"  FROM t_main AS a WHERE {p} GROUP BY {mode}"
                f") AS r WHERE r.flag IS NULL OR r.grp = 1"
            )
        # Ungrouped aggregate on empty/filtered table with HAVING
        tbl = self.rng.choice(("t_empty", "t_nulls", "t_main"))
        where_c = self.rng.choice(("1 = 0", self._pred("a", tbl, 1)))
        having_c = self.rng.choice(
            ("HAVING COUNT(*) = 0", "HAVING COUNT(*) >= 0", "HAVING MAX(a.id) IS NULL", "")
        )
        return (
            f"SELECT COUNT(*) AS c, COUNT(a.id) AS ci, SUM(a.id) AS s, AVG(a.id) AS av "
            f"FROM {tbl} AS a WHERE {where_c} {having_c}"
        )

    # 11. Set operations + pushdown_projections + pushdown_predicates traps
    def gen_setop_and_pushdown_traps(self) -> str:
        variant = self.rng.randint(0, 4)
        p1 = self._pred("a", "t_main", 1)
        p2 = self._pred("b", "t_dim", 1)
        p3 = self._pred("c", "t_rel", 1)
        ops = (
            ("UNION", "UNION ALL", "INTERSECT", "INTERSECT ALL", "EXCEPT", "EXCEPT ALL")
            if self.is_duckdb
            else ("UNION", "UNION ALL", "INTERSECT", "EXCEPT")
        )
        op1 = self.rng.choice(ops)
        op2 = self.rng.choice(ops)

        if variant == 0:
            # 3-way set op wrapped in outer projection pruning + WHERE pushdown!
            if self.is_duckdb:
                return (
                    f"SELECT u.x FROM ("
                    f"  (SELECT a.id AS x, a.grp AS y, a.sval AS z FROM t_main AS a WHERE {p1} "
                    f"   {op1} "
                    f"   SELECT b.id AS p, b.grp AS q, b.code AS r FROM t_dim AS b WHERE {p2}) "
                    f"  {op2} "
                    f"  SELECT c.ref_id, c.grp, c.label FROM t_rel AS c WHERE {p3}"
                    f") AS u WHERE u.x IS NOT NULL OR u.y = 1"
                )
            return (
                f"SELECT u.x FROM ("
                f"  SELECT a.id AS x, a.grp AS y, a.sval AS z FROM t_main AS a WHERE {p1} "
                f"  {op1} "
                f"  SELECT b.id AS p, b.grp AS q, b.code AS r FROM t_dim AS b WHERE {p2} "
                f"  {op2} "
                f"  SELECT c.ref_id, c.grp, c.label FROM t_rel AS c WHERE {p3}"
                f") AS u WHERE u.x IS NOT NULL OR u.y = 1"
            )
        if variant == 1 and self.is_duckdb:
            # UNION BY NAME wrapped in derived table with outer projection pruning & WHERE!
            uop = self.rng.choice(("UNION BY NAME", "UNION ALL BY NAME"))
            return (
                f"SELECT u.id, u.score FROM ("
                f"  SELECT a.id, a.grp, a.ival FROM t_main AS a WHERE {p1} "
                f"  {uop} "
                f"  SELECT b.grp, b.id, b.score FROM t_dim AS b WHERE {p2}"
                f") AS u WHERE u.id IS NOT NULL OR u.score IS NULL"
            )
        if variant == 2:
            # Set op with NULL literal and mixed numeric types (INT vs DOUBLE) + outer JOIN
            return (
                f"SELECT u.id, u.v, c.weight FROM ("
                f"  SELECT a.id, a.ival AS v FROM t_main AS a WHERE {p1} "
                f"  {op1} "
                f"  SELECT b.id, b.score AS v FROM t_dim AS b WHERE {p2} "
                f"  {op2} "
                f"  SELECT e.id, NULL AS v FROM t_nulls AS e"
                f") AS u LEFT JOIN t_rel AS c ON u.id = c.ref_id "
                f"WHERE u.v IS NULL OR u.v >= 0"
            )
        if variant == 3:
            # Branch-level ORDER BY + LIMIT inside set operation
            if self.is_duckdb:
                return (
                    f"(SELECT a.id, a.grp FROM t_main AS a ORDER BY a.id ASC NULLS LAST, a.grp ASC NULLS LAST, a.ival ASC NULLS LAST, a.sval ASC NULLS LAST LIMIT 4) "
                    f"{op1} "
                    f"(SELECT b.id, b.grp FROM t_dim AS b ORDER BY b.id ASC NULLS LAST, b.grp ASC NULLS LAST, b.score ASC NULLS LAST, b.code ASC NULLS LAST LIMIT 3)"
                )
            return (
                f"SELECT u.id, u.grp FROM ("
                f"  SELECT id, grp FROM (SELECT a.id, a.grp FROM t_main AS a ORDER BY a.id, a.grp, a.ival, a.sval LIMIT 4) "
                f"  {op1} "
                f"  SELECT id, grp FROM (SELECT b.id, b.grp FROM t_dim AS b ORDER BY b.id, b.grp, b.score, b.code LIMIT 3)"
                f") AS u WHERE u.id IS NOT NULL"
            )
        # Set op with outer GROUP BY & HAVING
        return (
            f"SELECT u.grp, COUNT(*) AS cnt FROM ("
            f"  SELECT a.id, a.grp FROM t_main AS a WHERE {p1} "
            f"  {op1} "
            f"  SELECT b.id, b.grp FROM t_dim AS b WHERE {p2}"
            f") AS u GROUP BY u.grp HAVING COUNT(*) >= 1"
        )

    # 12. Compositional recursive random SQL generator (multi-layer pass interactions!)
    def _gen_comp_source(self, depth: int, alias: str) -> tuple[str, list[str]]:
        if depth <= 0 or self.rng.random() < 0.45:
            tbl = self.rng.choice(("t_main", "t_dim", "t_rel", "t_empty", "t_nulls"))
            cols = {
                "t_main": ["id", "grp", "ival"],
                "t_dim": ["id", "grp", "score"],
                "t_rel": ["id", "grp", "weight"],
                "t_empty": ["id", "grp", "weight"],
                "t_nulls": ["id", "grp", "weight"],
            }[tbl]
            if self.rng.random() < 0.2:
                return (
                    f"(SELECT id, grp, {cols[2]} AS v FROM {tbl} WHERE {self._pred(tbl, tbl, 1)}) AS {alias}",
                    ["id", "grp", "v"],
                )
            return f"{tbl} AS {alias}", cols
        sub_sql, sub_cols = self._gen_comp_select(depth - 1)
        if self.rng.random() < 0.25 and len(sub_cols) >= 2:
            # Explicit derived table column alias list
            renamed = [f"c{i}" for i in range(len(sub_cols))]
            return f"({sub_sql}) AS {alias}({', '.join(renamed)})", renamed
        return f"({sub_sql}) AS {alias}", sub_cols

    def _gen_comp_select(self, depth: int) -> tuple[str, list[str]]:
        # Occasionally build a set operation of two compositional selects
        if depth >= 1 and self.rng.random() < 0.22:
            op = self.rng.choice(
                ("UNION", "UNION ALL", "INTERSECT", "EXCEPT", "INTERSECT ALL", "EXCEPT ALL")
                if self.is_duckdb
                else ("UNION", "UNION ALL", "INTERSECT", "EXCEPT")
            )
            s1, c1 = self._gen_comp_select(depth - 1)
            s2, _ = self._gen_comp_select(depth - 1)
            if self.is_duckdb and self.rng.random() < 0.4:
                return f"({s1}) {op} ({s2})", c1
            return f"{s1} {op} {s2}", c1

        lhs_alias = self.rng.choice(("a", "s1", "x"))
        lhs_sql, lhs_cols = self._gen_comp_source(depth, lhs_alias)
        sources: list[tuple[str, list[str]]] = [(lhs_alias, lhs_cols)]

        join_sql_parts: list[str] = []
        num_joins = self.rng.randint(0, 2)
        used_aliases = {lhs_alias}
        for j in range(num_joins):
            rhs_alias = self.rng.choice(("b", "c", "s2", "y", "z"))
            while rhs_alias in used_aliases:
                rhs_alias = f"j{j}"
            used_aliases.add(rhs_alias)
            rhs_sql, rhs_cols = self._gen_comp_source(depth - 1, rhs_alias)

            join_choices = [
                "INNER JOIN",
                "LEFT JOIN",
                "RIGHT JOIN",
                "FULL OUTER JOIN",
                "CROSS JOIN",
                ",",
            ]
            if self.is_duckdb:
                join_choices.extend(("SEMI JOIN", "ANTI JOIN"))
            jtype = self.rng.choice(join_choices)

            prev_alias, prev_cols = self.rng.choice(sources)
            c_left = f"{prev_alias}.{prev_cols[0]}"
            c_right = f"{rhs_alias}.{rhs_cols[0]}"

            if jtype == ",":
                join_sql_parts.append(f", {rhs_sql}")
                sources.append((rhs_alias, rhs_cols))
            elif jtype == "CROSS JOIN":
                join_sql_parts.append(f" CROSS JOIN {rhs_sql}")
                sources.append((rhs_alias, rhs_cols))
            else:
                on_variant = self.rng.randint(0, 4)
                if on_variant == 0:
                    on_cond = f"{c_left} = {c_right}"
                elif on_variant == 1:
                    on_cond = f"{c_left} = {c_right} AND {rhs_alias}.{rhs_cols[1]} IS NOT NULL"
                elif on_variant == 2:
                    on_cond = f"{c_left} IS NOT DISTINCT FROM {c_right}"
                elif on_variant == 3:
                    on_cond = f"{c_left} = {c_right} OR ({prev_alias}.{prev_cols[1]} = {rhs_alias}.{rhs_cols[1]} AND {c_right} IS NOT NULL)"
                else:
                    on_cond = f"COALESCE({c_left}, -1) = COALESCE({c_right}, -1)"
                join_sql_parts.append(f" {jtype} {rhs_sql} ON {on_cond}")
                if jtype not in ("SEMI JOIN", "ANTI JOIN"):
                    sources.append((rhs_alias, rhs_cols))

        # Build WHERE clause combining local columns, 3VL, and optional correlated subquery
        where_parts: list[str] = []
        if self.rng.random() < 0.7:
            sa, sc = self.rng.choice(sources)
            c0, c1 = f"{sa}.{sc[0]}", f"{sa}.{sc[1]}"
            where_parts.append(
                self.rng.choice(
                    (
                        f"{c0} > 0 OR {c1} IS NULL",
                        f"NOT ({c0} = 1 AND {c1} = 1)",
                        f"COALESCE({c0}, 0) BETWEEN 0 AND 5",
                        f"{c0} IN (1, 2, NULL) OR {c1} IS NOT NULL",
                        f"({c0} = {c1}) OR ({c0} IS NULL)",
                        f"CASE WHEN {c0} IS NULL THEN 1 ELSE {c0} END >= 1",
                    )
                )
            )
        if depth >= 1 and self.rng.random() < 0.4:
            sa, sc = sources[0]
            sub_tbl = self.rng.choice(("t_dim", "t_rel", "t_empty", "t_nulls"))
            sub_kind = self.rng.randint(0, 4)
            if sub_kind == 0:
                neg = self.rng.choice(("", "NOT "))
                where_parts.append(
                    f"{neg}EXISTS (SELECT 1 FROM {sub_tbl} AS sq WHERE sq.grp = {sa}.{sc[1]} AND sq.id > {sa}.{sc[0]})"
                )
            elif sub_kind == 1:
                neg = self.rng.choice(("", "NOT "))
                where_parts.append(
                    f"{sa}.{sc[0]} {neg}IN (SELECT sq.id FROM {sub_tbl} AS sq WHERE sq.grp = {sa}.{sc[1]})"
                )
            elif sub_kind == 2:
                where_parts.append(
                    f"(SELECT COUNT(*) FROM {sub_tbl} AS sq WHERE sq.grp = {sa}.{sc[1]}) >= {self.rng.choice((0, 1))}"
                )
            elif sub_kind == 3 and self.is_duckdb:
                q = self.rng.choice(("ANY", "ALL"))
                op = self.rng.choice(("=", "<>", ">"))
                where_parts.append(
                    f"{sa}.{sc[0]} {op} {q} (SELECT sq.id FROM {sub_tbl} AS sq WHERE sq.grp = {sa}.{sc[1]})"
                )
            else:
                where_parts.append(
                    f"EXISTS (SELECT 1 FROM {sub_tbl} AS sq WHERE COALESCE(sq.grp, 0) = COALESCE({sa}.{sc[1]}, 0))"
                )

        where_sql = (
            f" WHERE {self.rng.choice((' AND ', ' OR ')).join(where_parts)}" if where_parts else ""
        )

        # Decide aggregation / distinct / window / plain projection (always output 3 cols: k1, k2, val)
        a0, c0s = sources[0]
        a_last, clast = sources[-1]
        mode = self.rng.randint(0, 4)
        if mode == 0:
            # Grouped aggregate
            having = (
                f" HAVING COUNT(*) >= {self.rng.choice((1, 2))} OR SUM({a0}.{c0s[0]}) IS NULL"
                if self.rng.random() < 0.5
                else ""
            )
            sql = (
                f"SELECT {a0}.{c0s[0]} AS k1, {a0}.{c0s[1]} AS k2, COUNT(*) AS val "
                f"FROM {lhs_sql}{''.join(join_sql_parts)}{where_sql} "
                f"GROUP BY {a0}.{c0s[0]}, {a0}.{c0s[1]}{having}"
            )
            return sql, ["k1", "k2", "val"]
        if mode == 1 and self.is_duckdb:
            # Window + QUALIFY
            sql = (
                f"SELECT {a0}.{c0s[0]} AS k1, {a_last}.{clast[1]} AS k2, "
                f"SUM({a0}.{c0s[0]}) OVER (PARTITION BY {a0}.{c0s[1]}) AS val "
                f"FROM {lhs_sql}{''.join(join_sql_parts)}{where_sql} "
                f"QUALIFY ROW_NUMBER() OVER (PARTITION BY {a0}.{c0s[1]} "
                f"ORDER BY {a0}.{c0s[0]} ASC NULLS LAST, {a_last}.{clast[1]} ASC NULLS LAST, {a_last}.{clast[0]} ASC NULLS LAST) <= 2"
            )
            return sql, ["k1", "k2", "val"]

        dist = "DISTINCT " if mode == 2 else ""
        val_expr = self.rng.choice(
            (
                f"COALESCE({a_last}.{clast[0]}, 0) + COALESCE({a0}.{c0s[1]}, 0)",
                f"CASE WHEN {a_last}.{clast[0]} IS NULL THEN -1 ELSE {a_last}.{clast[0]} END",
                f"CAST({a0}.{c0s[0]} AS INT)",
                f"{a_last}.{clast[1]}",
            )
        )
        sql = (
            f"SELECT {dist}{a0}.{c0s[0]} AS k1, {a_last}.{clast[1]} AS k2, {val_expr} AS val "
            f"FROM {lhs_sql}{''.join(join_sql_parts)}{where_sql}"
        )
        return sql, ["k1", "k2", "val"]

    def gen_compositional_query(self) -> str:
        depth = self.rng.choice((1, 2))
        body, cols = self._gen_comp_select(depth)
        if self.rng.random() < 0.35:
            # Wrap in outer CTE + self-join or filter
            cte_mat = "MATERIALIZED " if self.rng.random() < 0.3 else ""
            if self.rng.random() < 0.5:
                return (
                    f"WITH c AS {cte_mat}({body}) "
                    f"SELECT c.{cols[0]}, c.{cols[2]} FROM c WHERE c.{cols[0]} IS NOT NULL OR c.{cols[1]} IS NULL"
                )
            return (
                f"WITH c(x, y, z) AS {cte_mat}({body}) "
                f"SELECT c1.x, c2.z FROM c AS c1 LEFT JOIN c AS c2 ON c1.x = c2.y"
            )
        return body

    # 13. DuckDB advanced features (PIVOT, UNPIVOT, DATE_TRUNC, STRUCT.*, VALUES, EXCLUDE/REPLACE, ASOF, LAMBDA)
    def gen_duckdb_advanced_features(self) -> str:
        variant = self.rng.randint(0, 9)
        p = self._pred("a", "t_main", 1)
        if variant == 0:
            # DATE_TRUNC comparisons across units & boundary vs non-boundary dates/timestamps
            unit = self.rng.choice(("day", "week", "month", "quarter", "year"))
            col = self.rng.choice(("a.dt", "a.ts"))
            op = self.rng.choice(("=", "<>", "<", "<=", ">", ">="))
            rhs = self.rng.choice(
                (
                    "DATE '2024-01-01'",
                    "DATE '2024-01-15'",
                    "DATE '2024-06-30'",
                    "TIMESTAMP '2024-01-01 00:00:00'",
                    "TIMESTAMP '2024-01-15 12:30:00'",
                    "'2024-01-01'",
                    "'2024-01-15'",
                )
            )
            return f"SELECT a.id, a.dt, a.ts FROM t_main AS a WHERE DATE_TRUNC('{unit}', {col}) {op} {rhs}"
        if variant == 1:
            # STRUCT star expansion & struct field access
            return self.rng.choice(
                (
                    "SELECT id, st.* FROM t_nested WHERE id IS NOT NULL",
                    "SELECT sub.a, sub.b FROM (SELECT id, st.* FROM t_nested) AS sub WHERE sub.a > 0",
                    "SELECT n.id, n.st.a, n.st.b FROM t_nested AS n WHERE (n.st).a IS NOT NULL OR n.grp = 1",
                )
            )
        if variant == 2:
            # VALUES with & without explicit column alias list + JOIN + WHERE
            if self.rng.random() < 0.5:
                return "SELECT v.col0, v.col1 FROM (VALUES (1, 'a'), (2, NULL), (NULL, 'b')) AS v WHERE v.col0 > 0 OR v.col1 IS NULL"
            return (
                f"SELECT a.id, v.y FROM t_main AS a "
                f"LEFT JOIN (VALUES (1, 'a'), (2, 'b'), (NULL, 'c')) AS v(x, y) ON a.id = v.x WHERE {p}"
            )
        if variant == 3:
            # PIVOT / UNPIVOT with outer filter & join
            if self.rng.random() < 0.5:
                return (
                    'SELECT p.id, p."1", p."2" FROM '
                    "(SELECT id, grp, ival FROM t_main) PIVOT (SUM(ival) FOR grp IN (1, 2)) AS p "
                    "WHERE p.id IS NOT NULL"
                )
            return (
                "SELECT u.id, u.col, u.val FROM "
                "(SELECT id, ival, grp FROM t_main) UNPIVOT (val FOR col IN (ival, grp)) AS u "
                "WHERE u.val > 0 OR u.col = 'grp'"
            )
        if variant == 4:
            # Star EXCLUDE / REPLACE / RENAME + derived table pushdown
            mode = self.rng.choice(
                (
                    "SELECT sub.id, sub.ival FROM (SELECT * EXCLUDE (ts, dt) FROM t_main) AS sub WHERE sub.ival > 0",
                    "SELECT sub.id, sub.ival FROM (SELECT * REPLACE (COALESCE(ival, 0) + 10 AS ival) FROM t_main) AS sub WHERE sub.ival > 5",
                    "SELECT sub.id, sub.x FROM (SELECT * RENAME (ival AS x) FROM t_main) AS sub WHERE sub.x IS NULL OR sub.x > 0",
                    "SELECT a.* EXCLUDE (ts, dt), b.* EXCLUDE (dt) FROM t_main AS a LEFT JOIN t_dim AS b ON a.id = b.id",
                )
            )
            return mode
        if variant == 5:
            # DuckDB LAMBDA & list comprehension with shadowing parameter names
            return self.rng.choice(
                (
                    "SELECT n.id, LIST_FILTER(n.arr, LAMBDA x : x > 0) AS pos FROM t_nested AS n",
                    "SELECT n.id, LIST_TRANSFORM(n.arr, LAMBDA id : id + n.id) AS sh FROM t_nested AS n",
                    "SELECT n.id, [x + 1 FOR x IN n.arr IF x IS NOT NULL AND x >= 0] AS comp FROM t_nested AS n",
                )
            )
        if variant == 6:
            # ASOF JOIN / POSITIONAL JOIN + outer WHERE
            if self.rng.random() < 0.5:
                return (
                    f"SELECT a.id, b.score FROM t_main AS a "
                    f"ASOF LEFT JOIN t_dim AS b ON a.grp = b.grp AND a.dt >= b.dt WHERE {p}"
                )
            return "SELECT a.id, b.code FROM t_main AS a POSITIONAL JOIN t_dim AS b"
        if variant == 7:
            # WITH RECURSIVE + outer filter + join
            return (
                "WITH RECURSIVE r(n, s) AS ("
                "  SELECT 1, 0 UNION ALL SELECT n + 1, s + n FROM r WHERE n < 4"
                ") SELECT r.n, r.s, d.code FROM r LEFT JOIN t_dim AS d ON r.n = d.id WHERE r.n >= 2"
            )
        if variant == 8:
            # Forward alias refs in SELECT & WHERE & HAVING
            return self.rng.choice(
                (
                    "SELECT ival + 1 AS x, x * 2 AS y FROM t_main WHERE x > 0",
                    "SELECT ival + 1 AS ival, ival * 2 AS y FROM t_main",
                    "SELECT grp + 1 AS grp, COUNT(*) AS cnt FROM t_main GROUP BY grp HAVING grp > 1",
                )
            )
        # Correlated EXISTS with multiple non-EQ predicates & NOT EXISTS
        neg = self.rng.choice(("", "NOT "))
        return (
            f"SELECT a.id FROM t_main AS a WHERE {neg}EXISTS ("
            f"  SELECT 1 FROM t_dim AS b WHERE b.grp = a.grp AND b.id > a.id AND b.score <> a.fval"
            f")"
        )

    # 14. SQLite-specific traps (IS/IS NOT, VALUES default cols, int div, correlated IN/EXISTS, dynamic typing)
    def gen_sqlite_traps(self) -> str:
        variant = self.rng.randint(0, 6)
        p = self._pred("a", "t_main", 1)
        if variant == 0:
            # SQLite IS / IS NOT null-safe equality
            op = self.rng.choice(("IS", "IS NOT"))
            return (
                f"SELECT a.id, b.id AS bid FROM t_main AS a "
                f"LEFT JOIN t_dim AS b ON a.id {op} b.id WHERE a.grp {op} 1"
            )
        if variant == 1:
            # SQLite VALUES default column names (column1, column2)
            return "SELECT v.column1, v.column2 FROM (VALUES (1, 'a'), (2, NULL)) AS v WHERE v.column1 > 0"
        if variant == 2:
            # SQLite integer division & dynamic typing + simplify
            return (
                f"SELECT a.id, 5 / 2 AS idiv, a.ival / 2 AS cdiv, a.sval + 0 AS snum, "
                f"IIF(a.ival > 0, 1, 0) AS ii FROM t_main AS a WHERE {p}"
            )
        if variant == 3:
            # SQLite correlated IN & non-EQ EXISTS (unnest_subqueries ARRAY_AGG/ARRAY_ANY bug!)
            if self.rng.random() < 0.5:
                return (
                    "SELECT a.id FROM t_main AS a "
                    "WHERE a.id IN (SELECT b.id FROM t_dim AS b WHERE b.grp = a.grp)"
                )
            return (
                "SELECT a.id FROM t_main AS a "
                "WHERE EXISTS (SELECT 1 FROM t_dim AS b WHERE b.grp = a.grp AND b.id > a.id)"
            )
        if variant == 4:
            # SQLite GROUP BY / HAVING / ORDER BY alias shadowing
            return self.rng.choice(
                (
                    "SELECT grp + 1 AS grp, COUNT(*) AS cnt FROM t_main GROUP BY grp HAVING grp > 1",
                    "SELECT id AS grp, SUM(ival) AS s FROM t_main GROUP BY grp ORDER BY grp, s",
                    "SELECT id, ival + 1 AS ival FROM t_main ORDER BY ival, id",
                )
            )
        if variant == 5:
            # SQLite MATERIALIZED CTE + self join
            return (
                f"WITH c AS MATERIALIZED (SELECT id, grp, ival FROM t_main WHERE {p}) "
                f"SELECT c1.id, c2.ival FROM c AS c1 LEFT JOIN c AS c2 ON c1.id = c2.grp"
            )
        # SQLite boolean-as-int predicates in WHERE / ON / CASE
        return (
            "SELECT a.id, CASE WHEN a.flag THEN 1 ELSE 0 END AS f "
            "FROM t_main AS a LEFT JOIN t_dim AS b ON a.id = b.id AND b.active "
            "WHERE a.flag OR NOT a.ival"
        )

    # 15. Deep compositional sqlglot.executor queries (comparable directly to live DuckDB & SQLite!)
    def gen_executor_query(self) -> str:
        variant = self.rng.randint(0, 14)
        p_a = self._pred("a", "t_main", 1, executor_safe=True)
        p_b = self._pred("b", "t_dim", 1, executor_safe=True)

        if variant == 0:
            # Hash join & nested loop join across INNER / LEFT / RIGHT / FULL / CROSS + empty/null tables
            left_tbl = self.rng.choice(("t_main", "t_empty", "t_nulls"))
            right_tbl = self.rng.choice(("t_dim", "t_empty", "t_nulls"))
            side = self.rng.choice(
                ("INNER JOIN", "LEFT JOIN", "RIGHT JOIN", "FULL OUTER JOIN", "CROSS JOIN")
            )
            if side == "CROSS JOIN":
                on_cl = ""
            else:
                on_cl = self.rng.choice(
                    (
                        " ON a.id = b.id",
                        " ON a.id = b.id AND a.grp = b.grp",
                        " ON a.id < b.id AND a.grp = b.grp",
                        " ON a.id = b.id OR a.grp = b.grp",
                    )
                )
            return (
                f"SELECT a.id, b.id AS bid, a.grp, b.grp AS bgrp "
                f"FROM {left_tbl} AS a {side} {right_tbl} AS b{on_cl} "
                f"WHERE a.id IS NOT NULL OR b.id IS NULL"
            )
        if variant == 1:
            # Quantified subqueries: EXISTS / NOT EXISTS / IN / NOT IN / ANY / ALL / scalar
            sub_tbl = self.rng.choice(("t_dim", "t_rel", "t_empty", "t_nulls"))
            p_sub = self._pred("b", sub_tbl, 1, executor_safe=True)
            mode = self.rng.randint(0, 5)
            if mode == 0:
                neg = self.rng.choice(("", "NOT "))
                return (
                    f"SELECT a.id, a.ival FROM t_main AS a "
                    f"WHERE {neg}EXISTS (SELECT 1 FROM {sub_tbl} AS b WHERE b.id = a.id AND {p_sub})"
                )
            if mode == 1:
                neg = self.rng.choice(("", "NOT "))
                corr = " AND b.grp = a.grp" if self.rng.random() < 0.5 else ""
                return (
                    f"SELECT a.id, a.grp FROM t_main AS a "
                    f"WHERE a.id {neg}IN (SELECT b.id FROM {sub_tbl} AS b WHERE {p_sub}{corr})"
                )
            if mode == 2:
                op = self.rng.choice(("=", "<>", ">", "<="))
                q = self.rng.choice(("ANY", "ALL"))
                corr = " AND b.grp = a.grp" if self.rng.random() < 0.4 else ""
                return (
                    f"SELECT a.id, a.ival FROM t_main AS a "
                    f"WHERE a.id {op} {q} (SELECT b.id FROM {sub_tbl} AS b WHERE {p_sub}{corr})"
                )
            if mode == 3:
                agg = self.rng.choice(("COUNT(*)", "COUNT(b.id)", "MAX(b.id)", "SUM(b.id)"))
                return (
                    f"SELECT a.id, (SELECT {agg} FROM {sub_tbl} AS b WHERE b.grp = a.grp) AS sc "
                    f"FROM t_main AS a WHERE {p_a}"
                )
            if mode == 4:
                return (
                    f"SELECT a.id FROM t_main AS a "
                    f"WHERE (SELECT COUNT(*) FROM {sub_tbl} AS b WHERE b.grp = a.grp) = 0"
                )
            return (
                f"WITH c AS (SELECT id, grp FROM t_dim WHERE {p_b}) "
                f"SELECT a.id FROM t_main AS a WHERE EXISTS (SELECT 1 FROM c WHERE c.id = a.id)"
            )
        if variant == 2:
            # Aggregates + GROUP BY expressions + mixed agg+group exprs + HAVING with agg AND group col!
            mode = self.rng.randint(0, 4)
            if mode == 0:
                return f"SELECT grp, SUM(ival) + grp AS s FROM t_main WHERE {p_a} GROUP BY grp"
            if mode == 1:
                return (
                    "SELECT grp, SUM(ival) AS s, COUNT(*) AS c FROM t_main "
                    "GROUP BY grp HAVING SUM(ival) > 0 AND grp = 1"
                )
            if mode == 2:
                return "SELECT grp + 1 AS g, COUNT(*) AS c, SUM(ival) AS s FROM t_main GROUP BY grp + 1"
            if mode == 3:
                return "SELECT COALESCE(grp, -1) AS g, COUNT(DISTINCT id) AS cd FROM t_main GROUP BY COALESCE(grp, -1)"
            return (
                "SELECT grp, COUNT(*) AS c FROM t_main GROUP BY grp "
                "ORDER BY SUM(ival) DESC NULLS LAST, grp ASC NULLS LAST"
            )
        if variant == 3:
            # Ungrouped aggregates on empty/all-NULL tables + HAVING + LIMIT 0
            tbl = self.rng.choice(("t_main", "t_dim", "t_empty", "t_nulls"))
            lim = " LIMIT 0" if self.rng.random() < 0.3 else ""
            return (
                f"SELECT COUNT(*) AS c, COUNT(a.id) AS ci, SUM(a.id) AS s, "
                f"MIN(a.id) AS mn, MAX(a.id) AS mx, AVG(a.id) AS av "
                f"FROM {tbl} AS a WHERE {self._pred('a', tbl, 1, executor_safe=True)}{lim}"
            )
        if variant == 4:
            # Set operations (including INTERSECT ALL / EXCEPT ALL) + ORDER BY + LIMIT + OFFSET
            op = self.rng.choice(
                ("UNION", "UNION ALL", "INTERSECT", "INTERSECT ALL", "EXCEPT", "EXCEPT ALL")
            )
            t1 = self.rng.choice(("t_main", "t_dim", "t_empty", "t_nulls"))
            t2 = self.rng.choice(("t_main", "t_dim", "t_empty", "t_nulls"))
            tail = (
                f" ORDER BY id ASC NULLS LAST, grp ASC NULLS LAST LIMIT {self.rng.choice((0, 3, 10))} OFFSET {self.rng.choice((0, 1))}"
                if self.rng.random() < 0.4
                else ""
            )
            return (
                f"SELECT a.id, a.grp FROM {t1} AS a WHERE {self._pred('a', t1, 1, executor_safe=True)} "
                f"{op} "
                f"SELECT b.id, b.grp FROM {t2} AS b WHERE {self._pred('b', t2, 1, executor_safe=True)}{tail}"
            )
        if variant == 5:
            # ORDER BY with NULLs (ASC/DESC, NULLS FIRST/LAST) + LIMIT + OFFSET + DISTINCT
            dist = "DISTINCT " if self.rng.random() < 0.5 else ""
            direction = self.rng.choice(("ASC", "DESC"))
            nulls = self.rng.choice(("", " NULLS FIRST", " NULLS LAST"))
            lim = self.rng.choice((0, 2, 5, 20))
            off = self.rng.choice((0, 1, 3, 12))
            return (
                f"SELECT {dist}a.id, a.grp, a.ival, a.sval FROM t_main AS a "
                f"ORDER BY a.id {direction}{nulls}, a.grp {direction}{nulls}, "
                f"a.ival {direction}{nulls}, a.sval {direction}{nulls} "
                f"LIMIT {lim} OFFSET {off}"
            )
        if variant == 6:
            # DISTINCT with duplicate column names & DISTINCT + GROUP BY
            if self.rng.random() < 0.5:
                return "SELECT DISTINCT a.id, b.id FROM t_main AS a INNER JOIN t_dim AS b ON a.grp = b.grp"
            return "SELECT DISTINCT a.grp, COUNT(*) AS cnt FROM t_main AS a GROUP BY a.grp"
        if variant == 7:
            # SUBSTRING / LIKE (with regex metachars!) / LOWER / UPPER / CONCAT / ABS / ROUND
            mode = self.rng.randint(0, 3)
            if mode == 0:
                start = self.rng.choice((-2, -1, 0, 1, 2))
                length = self.rng.choice((1, 2, 5))
                return f"SELECT id, SUBSTRING(sval, {start}, {length}) AS ss FROM t_main WHERE sval IS NOT NULL"
            if mode == 1:
                pat = self.rng.choice(("1.5", "1_5", "a%", "%0%", " 10 ", "[a]"))
                return f"SELECT id, sval FROM t_main WHERE sval LIKE '{pat}'"
            if mode == 2:
                return (
                    f"SELECT id, ABS(ival) AS av, ROUND(fval, 1) AS rv, "
                    f"LOWER(sval) AS ls, UPPER(sval) AS us FROM t_main WHERE {p_a}"
                )
            return f"SELECT id, CONCAT(COALESCE(sval, ''), '_x') AS cx FROM t_main WHERE {p_a}"
        if variant == 8:
            # Multi-step CTEs + derived tables + 3-way join
            return (
                f"WITH c1 AS (SELECT id, grp, COALESCE(ival, 0) AS v FROM t_main WHERE {p_a}), "
                f"c2 AS (SELECT grp, SUM(v) AS sv, COUNT(*) AS cnt FROM c1 GROUP BY grp) "
                f"SELECT c1.id, c1.grp, c2.sv, d.score "
                f"FROM c1 LEFT JOIN c2 ON c1.grp = c2.grp "
                f"LEFT JOIN t_dim AS d ON c1.id = d.id"
            )
        if variant == 9:
            # 3VL boolean algebra in SELECT & WHERE + CASE + COALESCE
            return (
                f"SELECT a.id, "
                f"CASE WHEN a.ival > 0 THEN a.ival * 2 WHEN a.ival = 0 THEN 0 ELSE -1 END AS c2, "
                f"CASE a.grp WHEN 1 THEN 10 WHEN NULL THEN 20 ELSE 0 END AS sc, "
                f"COALESCE(a.ival, a.grp, -1) AS co "
                f"FROM t_main AS a WHERE {p_a}"
            )
        if variant == 10:
            # Arithmetic, division, modulo, CAST in executor
            return (
                "SELECT a.id, a.ival + a.fval AS s, a.ival / 2 AS d, "
                "CAST(a.ival AS VARCHAR) AS vs, CAST(a.fval AS INT) AS fi "
                "FROM t_main AS a WHERE a.ival IS NOT NULL AND a.fval IS NOT NULL"
            )
        if variant == 11:
            # Derived table with GROUP BY + outer WHERE + outer JOIN
            return (
                "SELECT a.id, g.cnt, g.mx FROM t_main AS a "
                "LEFT JOIN (SELECT grp, COUNT(*) AS cnt, MAX(score) AS mx FROM t_dim GROUP BY grp) AS g "
                "ON a.grp = g.grp WHERE g.cnt IS NULL OR g.cnt >= 1"
            )
        if variant == 12:
            # Correlated EXISTS with non-EQ predicate (exercises executor + unnest_subqueries!)
            return (
                "SELECT a.id FROM t_main AS a "
                "WHERE EXISTS (SELECT 1 FROM t_dim AS b WHERE b.grp = a.grp AND b.id > a.id)"
            )
        if variant == 13:
            # GROUP BY + ORDER BY + LIMIT + OFFSET (deterministic!)
            return (
                "SELECT grp, COUNT(*) AS cnt FROM t_main GROUP BY grp "
                "ORDER BY grp ASC NULLS LAST LIMIT 2 OFFSET 1"
            )
        # DATE & TIMESTAMP comparisons in executor
        return (
            "SELECT a.id, a.dt, a.ts FROM t_main AS a "
            "WHERE a.dt >= DATE '2024-01-15' OR a.dt IS NULL"
        )

    def available_families(self) -> dict[str, Callable[[], str]]:
        fams: dict[str, Callable[[], str]] = {
            "cte": self.gen_shadowed_and_aliased_ctes,
            "subquery": self.gen_correlated_and_quantified_subqueries,
            "join": self.gen_complex_join_topologies,
            "elim_join": self.gen_eliminate_joins_traps,
            "3vl": self.gen_3vl_and_simplify_traps,
            "types": self.gen_type_cast_and_canonicalize_traps,
            "merge": self.gen_merge_subqueries_traps,
            "agg": self.gen_group_by_having_agg_traps,
            "setop": self.gen_setop_and_pushdown_traps,
            "comp": self.gen_compositional_query,
        }
        if self.is_duckdb:
            fams["lateral_tvf"] = self.gen_lateral_and_tvf_duckdb
            fams["qualify_win"] = self.gen_qualify_window_distinct_on_duckdb
            fams["duckdb_adv"] = self.gen_duckdb_advanced_features
        else:
            fams["sqlite_traps"] = self.gen_sqlite_traps
        return fams

    def generate(self, allowed_families: Sequence[str] | None = None) -> tuple[str, str]:
        fams = self.available_families()
        keys = [k for k in (allowed_families or tuple(fams.keys())) if k in fams]
        if not keys:
            keys = list(fams.keys())
        fam = self.rng.choice(keys)
        return fam, fams[fam]()


# ---------------------------------------------------------------------------
# Fuzz campaign driver
# ---------------------------------------------------------------------------


def _dedup_signature(f: DiffFinding) -> tuple[str, str, str | None, str]:
    err_head = f.detail.split("\n", 1)[0][:120]
    return (
        f.engine,
        f.kind,
        f.culprit_rule,
        err_head
        if ("error" in f.kind or "exception" in f.kind or "crash" in f.kind)
        else f.original_sql,
    )


def run_diff_fuzz(
    cases: int = 300,
    seed: int = 1337,
    engines: Sequence[str] = ("duckdb", "sqlite", "executor"),
    families: Sequence[str] | None = None,
    minimize: bool = True,
    max_minimize: int = 40,
    check_passes: bool = False,
) -> tuple[dict[str, int], dict[str, int], list[DiffFinding]]:
    rng = random.Random(seed)
    want_duckdb = "duckdb" in engines and has_duckdb()
    want_sqlite = "sqlite" in engines
    want_executor = "executor" in engines

    duckdb_runner = DuckDBRunner() if (want_duckdb or (want_executor and has_duckdb())) else None
    sqlite_runner = (
        SQLiteRunner() if (want_sqlite or (want_executor and duckdb_runner is None)) else None
    )
    executor_tables = build_executor_tables() if want_executor else {}

    counts: dict[str, int] = {e: 0 for e in engines}
    skipped: dict[str, int] = {e: 0 for e in engines}
    findings: list[DiffFinding] = []
    seen_raw: set[tuple[str, str, str | None, str]] = set()
    seen_min: set[tuple[str, str, str | None, str]] = set()
    minimized_count = 0

    gen_duck = DeepOptimizerFuzzGenerator(rng, dialect="duckdb")
    gen_sqlite = DeepOptimizerFuzzGenerator(rng, dialect="sqlite")
    gen_exec = DeepOptimizerFuzzGenerator(rng, dialect="duckdb" if duckdb_runner else "sqlite")

    def _record_opt_finding(
        div: DiffFinding,
        schema: dict[str, object],
        run_fn: Callable[[str], list[tuple[Any, ...]]],
        allow_min: bool = True,
    ) -> None:
        nonlocal minimized_count
        raw_sig = _dedup_signature(div)
        if raw_sig in seen_raw:
            return
        seen_raw.add(raw_sig)
        if minimize and allow_min and minimized_count < max_minimize:
            div = minimize_opt_finding(div, schema, run_fn)
            minimized_count += 1
        min_key = (div.engine, div.kind, div.culprit_rule, div.original_sql)
        if min_key not in seen_min:
            seen_min.add(min_key)
            findings.append(div)

    try:
        for idx in range(cases):
            # 1. DuckDB optimizer differential fuzzing
            if want_duckdb and duckdb_runner is not None:
                fam, sql = gen_duck.generate(families)
                try:
                    orig_rows = duckdb_runner.execute(sql)
                except Exception:
                    skipped["duckdb"] += 1
                else:
                    counts["duckdb"] += 1
                    div = check_optimizer_diff(
                        sql=sql,
                        engine="duckdb",
                        dialect="duckdb",
                        schema=DUCKDB_OPT_SCHEMA,
                        run_fn=duckdb_runner.execute,
                        family=fam,
                        bisect=True,
                        allow_orig_error=False,
                        precomputed_orig_rows=orig_rows,
                    )
                    if div is not None:
                        _record_opt_finding(div, DUCKDB_OPT_SCHEMA, duckdb_runner.execute)
                    elif check_passes and idx % 4 == 0:
                        ordered = _has_deterministic_order(sql, "duckdb", orig_rows)
                        for pdiv in check_individual_passes(
                            sql,
                            "duckdb",
                            "duckdb",
                            DUCKDB_OPT_SCHEMA,
                            duckdb_runner.execute,
                            orig_rows,
                            ordered,
                            fam,
                        ):
                            _record_opt_finding(
                                pdiv, DUCKDB_OPT_SCHEMA, duckdb_runner.execute, allow_min=False
                            )

            # 2. SQLite optimizer differential fuzzing
            if want_sqlite and sqlite_runner is not None:
                fam, sql = gen_sqlite.generate(families)
                try:
                    orig_rows = sqlite_runner.execute(sql)
                except Exception:
                    skipped["sqlite"] += 1
                else:
                    counts["sqlite"] += 1
                    div = check_optimizer_diff(
                        sql=sql,
                        engine="sqlite",
                        dialect="sqlite",
                        schema=SQLITE_OPT_SCHEMA,
                        run_fn=sqlite_runner.execute,
                        family=fam,
                        bisect=True,
                        allow_orig_error=False,
                        precomputed_orig_rows=orig_rows,
                    )
                    if div is not None:
                        _record_opt_finding(div, SQLITE_OPT_SCHEMA, sqlite_runner.execute)
                    elif check_passes and idx % 4 == 0:
                        ordered = _has_deterministic_order(sql, "sqlite", orig_rows)
                        for pdiv in check_individual_passes(
                            sql,
                            "sqlite",
                            "sqlite",
                            SQLITE_OPT_SCHEMA,
                            sqlite_runner.execute,
                            orig_rows,
                            ordered,
                            fam,
                        ):
                            _record_opt_finding(
                                pdiv, SQLITE_OPT_SCHEMA, sqlite_runner.execute, allow_min=False
                            )

            # 3. sqlglot.executor differential fuzzing vs live DuckDB (or SQLite fallback)
            if want_executor:
                esql = gen_exec.gen_executor_query()
                ref_engine = "duckdb" if duckdb_runner is not None else "sqlite"
                ref_fn = (
                    duckdb_runner.execute
                    if duckdb_runner is not None
                    else (sqlite_runner.execute if sqlite_runner is not None else None)
                )
                assert ref_fn is not None
                ref_dialect = "duckdb" if duckdb_runner is not None else "sqlite"
                coerce_bool = duckdb_runner is None
                try:
                    ref_rows = ref_fn(esql)
                except Exception:
                    skipped["executor"] += 1
                else:
                    counts["executor"] += 1
                    ediv = check_executor_diff(
                        sql=esql,
                        ref_engine=ref_engine,
                        dialect=ref_dialect,
                        ref_run_fn=ref_fn,
                        executor_tables=executor_tables,
                        family="executor",
                        coerce_bool=coerce_bool,
                        precomputed_ref_rows=ref_rows,
                    )
                    if ediv is not None:
                        raw_sig = _dedup_signature(ediv)
                        if raw_sig not in seen_raw:
                            seen_raw.add(raw_sig)
                            if minimize and minimized_count < max_minimize:
                                ediv = minimize_executor_finding(
                                    ediv,
                                    ref_engine=ref_engine,
                                    ref_run_fn=ref_fn,
                                    executor_tables=executor_tables,
                                    coerce_bool=coerce_bool,
                                )
                                minimized_count += 1
                            min_key = (ediv.engine, ediv.kind, ediv.culprit_rule, ediv.original_sql)
                            if min_key not in seen_min:
                                seen_min.add(min_key)
                                findings.append(ediv)
    finally:
        if duckdb_runner is not None:
            duckdb_runner.close()
        if sqlite_runner is not None:
            sqlite_runner.close()

    return counts, skipped, findings


# ---------------------------------------------------------------------------
# Fast, deterministic unittest smoke suite (< 3s)
# ---------------------------------------------------------------------------

SMOKE_PORTABLE_QUERIES: tuple[str, ...] = (
    # Column-aliased CTE + aggregate + LEFT JOIN
    (
        "WITH c(x, y, v) AS (SELECT id, grp, COALESCE(ival, 0) FROM t_main WHERE ival IS NOT NULL), "
        "d(y, sv) AS (SELECT y, SUM(v) FROM c GROUP BY y) "
        "SELECT c.x, c.y, d.sv FROM c LEFT JOIN d ON c.y = d.y"
    ),
    # 3VL NULL & simple CASE
    "SELECT id, CASE ival WHEN 10 THEN 1 WHEN 0 THEN 0 ELSE -1 END AS c FROM t_main WHERE NOT (ival = 10 OR sval IS NULL)",
    # Aggregate FILTER (WHERE ...)
    "SELECT grp, COUNT(*) FILTER (WHERE ival > 0) AS pos_cnt, SUM(ival) AS s FROM t_main GROUP BY grp",
    # Parenthesized join
    "SELECT a.id, b.code, c.weight FROM t_main AS a LEFT JOIN (t_dim AS b INNER JOIN t_rel AS c ON b.id = c.ref_id) ON a.id = b.id",
    # Non-NULL-propagating derived table on LEFT JOIN
    "SELECT a.id, sub.v FROM t_main AS a LEFT JOIN (SELECT b.id, COALESCE(b.score, 0.0) AS v FROM t_dim AS b) AS sub ON a.id = sub.id",
    # 3-way set operation with outer filter
    "SELECT u.x FROM (SELECT id AS x, grp AS y FROM t_main UNION SELECT id, grp FROM t_dim EXCEPT SELECT ref_id, grp FROM t_rel) AS u WHERE u.x IS NOT NULL",
    # Correlated EXISTS + NOT EXISTS on empty table
    "SELECT a.id FROM t_main AS a WHERE EXISTS (SELECT 1 FROM t_dim AS b WHERE b.id = a.id) AND NOT EXISTS (SELECT 1 FROM t_empty AS e WHERE e.id = a.id)",
)

SMOKE_DUCKDB_QUERIES: tuple[str, ...] = (
    # LATERAL with column alias list
    (
        "SELECT a.id, lat.x, lat.y FROM t_main AS a "
        "LEFT JOIN LATERAL ("
        "  SELECT b.id, COALESCE(b.score, 0.0) + COALESCE(a.ival, 0) "
        "  FROM t_dim AS b WHERE b.grp = a.grp "
        "  ORDER BY b.id ASC NULLS LAST, b.score ASC NULLS LAST, b.code ASC NULLS LAST LIMIT 1"
        ") AS lat(x, y) ON TRUE"
    ),
    # UNNEST + STRUCT access
    "SELECT n.id, n.st.a AS sa, u.elem FROM t_nested AS n LEFT JOIN UNNEST(n.arr) AS u(elem) ON TRUE",
    # Named WINDOW + QUALIFY
    (
        "SELECT a.id, a.grp, ROW_NUMBER() OVER w AS rn "
        "FROM t_main AS a "
        "WINDOW w AS (PARTITION BY a.grp ORDER BY a.id ASC NULLS LAST, a.ival ASC NULLS LAST, a.fval ASC NULLS LAST, a.sval ASC NULLS LAST) "
        "QUALIFY rn = 1"
    ),
    # SEMI / ANTI joins
    "SELECT a.id FROM t_main AS a SEMI JOIN t_dim AS b ON a.id = b.id",
    "SELECT a.id FROM t_main AS a ANTI JOIN t_dim AS b ON a.id = b.id",
    # DATE / TIMESTAMP comparisons & functions
    "SELECT a.id, EXTRACT(YEAR FROM a.dt) AS yr FROM t_main AS a WHERE a.dt >= DATE '2024-01-15' OR a.dt IS NULL",
    # UNION BY NAME
    "SELECT u.id, u.score FROM (SELECT id, grp FROM t_main UNION BY NAME SELECT grp, id, score FROM t_dim) AS u WHERE u.id IS NOT NULL",
)

SMOKE_EXECUTOR_QUERIES: tuple[str, ...] = (
    "SELECT id, ival, fval FROM t_main WHERE ival > 0 AND sval IS NOT NULL",
    "SELECT a.id, b.score FROM t_main AS a LEFT JOIN t_dim AS b ON a.id = b.id WHERE b.score IS NULL",
    "SELECT grp, COUNT(*) AS cnt, SUM(ival) AS s FROM t_main GROUP BY grp HAVING COUNT(*) >= 1",
    "SELECT a.id FROM t_main AS a WHERE EXISTS (SELECT 1 FROM t_dim AS b WHERE b.id = a.id)",
    "SELECT id, grp FROM t_main UNION ALL SELECT id, grp FROM t_dim",
    "SELECT id, dt FROM t_main WHERE dt >= DATE '2024-01-15' OR dt IS NULL",
)


class TestOptDiffFuzzer(unittest.TestCase):
    sqlite_runner: SQLiteRunner
    duckdb_runner: DuckDBRunner | None
    executor_tables: dict[str, ExecutorTable]

    @classmethod
    def setUpClass(cls) -> None:
        cls.sqlite_runner = SQLiteRunner()
        cls.duckdb_runner = DuckDBRunner() if has_duckdb() else None
        cls.executor_tables = build_executor_tables()

    @classmethod
    def tearDownClass(cls) -> None:
        cls.sqlite_runner.close()
        if cls.duckdb_runner is not None:
            cls.duckdb_runner.close()

    def test_smoke_sqlite_optimizer_equivalence(self) -> None:
        for sql in SMOKE_PORTABLE_QUERIES:
            with self.subTest(sql=sql):
                div = check_optimizer_diff(
                    sql=sql,
                    engine="sqlite",
                    dialect="sqlite",
                    schema=SQLITE_OPT_SCHEMA,
                    run_fn=self.sqlite_runner.execute,
                    bisect=True,
                    allow_orig_error=False,
                )
                self.assertIsNone(div, msg=f"SQLite optimizer divergence: {div}")

    def test_smoke_duckdb_optimizer_equivalence(self) -> None:
        if self.duckdb_runner is None:
            self.skipTest("duckdb is not installed")
        assert self.duckdb_runner is not None
        for sql in SMOKE_PORTABLE_QUERIES + SMOKE_DUCKDB_QUERIES:
            with self.subTest(sql=sql):
                div = check_optimizer_diff(
                    sql=sql,
                    engine="duckdb",
                    dialect="duckdb",
                    schema=DUCKDB_OPT_SCHEMA,
                    run_fn=self.duckdb_runner.execute,
                    bisect=True,
                    allow_orig_error=False,
                )
                self.assertIsNone(div, msg=f"DuckDB optimizer divergence: {div}")

    def test_smoke_executor_vs_duckdb(self) -> None:
        if self.duckdb_runner is None:
            self.skipTest("duckdb is not installed")
        assert self.duckdb_runner is not None
        for sql in SMOKE_EXECUTOR_QUERIES:
            with self.subTest(sql=sql):
                div = check_executor_diff(
                    sql=sql,
                    ref_engine="duckdb",
                    dialect="duckdb",
                    ref_run_fn=self.duckdb_runner.execute,
                    executor_tables=self.executor_tables,
                    allow_ref_error=False,
                    allow_unimplemented=False,
                )
                self.assertIsNone(div, msg=f"Executor divergence: {div}")

    def test_executor_strict_flags_reject_invalid_and_unimplemented(self) -> None:
        if self.duckdb_runner is None:
            self.skipTest("duckdb is not installed")
        assert self.duckdb_runner is not None
        bad_ref = check_executor_diff(
            sql="SELECT nonexistent_col FROM t_main",
            ref_engine="duckdb",
            dialect="duckdb",
            ref_run_fn=self.duckdb_runner.execute,
            executor_tables=self.executor_tables,
            allow_ref_error=False,
            allow_unimplemented=False,
        )
        self.assertIsNotNone(bad_ref)
        assert bad_ref is not None
        self.assertEqual(bad_ref.kind, "ref_exec_error")

        unimpl = check_executor_diff(
            sql="SELECT NULLIF(id, 1) FROM t_main",
            ref_engine="duckdb",
            dialect="duckdb",
            ref_run_fn=self.duckdb_runner.execute,
            executor_tables=self.executor_tables,
            allow_ref_error=False,
            allow_unimplemented=False,
        )
        self.assertIsNotNone(unimpl)
        assert unimpl is not None
        self.assertEqual(unimpl.kind, "executor_crash")

    def test_has_deterministic_order_requires_full_projection_coverage(self) -> None:
        two_rows = [(1, 10), (2, 20)]
        one_col_rows = [(1,), (2,)]
        # Non-projected ORDER BY column must NOT be treated as deterministic (even for 1 col!)
        self.assertFalse(
            _has_deterministic_order(
                "SELECT a.id FROM t_main AS a ORDER BY a.grp", "duckdb", one_col_rows
            )
        )
        # Same count of ORDER BY items as projections, but ordering by non-projected cols -> False
        self.assertFalse(
            _has_deterministic_order(
                "SELECT a.id, a.ival FROM t_main AS a ORDER BY a.grp, a.flag", "duckdb", two_rows
            )
        )
        # Covering every projection by expression, alias, or ordinal -> True
        self.assertTrue(
            _has_deterministic_order(
                "SELECT a.id, a.ival AS v FROM t_main AS a ORDER BY a.id, v", "duckdb", two_rows
            )
        )
        self.assertTrue(
            _has_deterministic_order(
                "SELECT a.id, a.ival FROM t_main AS a ORDER BY 1, 2", "duckdb", two_rows
            )
        )
        self.assertTrue(
            _has_deterministic_order(
                "SELECT id, grp FROM t_main UNION SELECT id, grp FROM t_dim ORDER BY id, grp",
                "duckdb",
                two_rows,
            )
        )

    def test_canonicalization_distinguishes_types(self) -> None:
        # DATE vs TIMESTAMP must not compare equal
        self.assertNotEqual(_canon_val(D1), _canon_val(TS1))
        # String vs numeric must not compare equal
        self.assertNotEqual(_canon_val("1"), _canon_val(1))
        # Struct dicts and arrays canonicalize deterministically
        self.assertEqual(
            _canon_val({"b": "x", "a": 1}),
            _canon_val({"a": decimal.Decimal("1.00"), "b": "x"}),
        )
        # -0.0 and 0.0 normalize identically
        self.assertEqual(_canon_val(-0.0), _canon_val(0.0))

    def test_generator_covers_all_families(self) -> None:
        rng = random.Random(7)
        gen = DeepOptimizerFuzzGenerator(rng, dialect="duckdb")
        for fam, fn in gen.available_families().items():
            with self.subTest(family=fam):
                sql = fn()
                self.assertTrue(sql.strip())
                parsed = sqlglot.parse_one(sql, read="duckdb")
                self.assertIsInstance(parsed, exp.Expr)


def _parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="High-yield differential fuzzer for SQLGlot optimizer & executor"
    )
    parser.add_argument("--cases", type=int, default=600, help="Cases per engine")
    parser.add_argument("--seed", type=int, default=1337, help="PRNG seed")
    parser.add_argument(
        "--engines",
        type=str,
        default="duckdb,sqlite,executor",
        help="Comma-separated engines: duckdb,sqlite,executor",
    )
    parser.add_argument(
        "--families",
        type=str,
        default="",
        help="Optional comma-separated generator families",
    )
    parser.add_argument("--no-minimize", action="store_true", help="Disable ddmin shrinking")
    parser.add_argument(
        "--max-minimize", type=int, default=40, help="Max unique findings to ddmin-shrink"
    )
    parser.add_argument(
        "--check-passes",
        action="store_true",
        help="Also verify individual optimizer passes & aggressive simplify options",
    )
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = _parse_args(argv)
    engines = tuple(e.strip() for e in args.engines.split(",") if e.strip())
    families = tuple(f.strip() for f in args.families.split(",") if f.strip()) or None
    t0 = time.perf_counter()
    counts, skipped, findings = run_diff_fuzz(
        cases=args.cases,
        seed=args.seed,
        engines=engines,
        families=families,
        minimize=not args.no_minimize,
        max_minimize=args.max_minimize,
        check_passes=args.check_passes,
    )
    elapsed = time.perf_counter() - t0

    severity = {
        "result_mismatch": 0,
        "order_mismatch": 1,
        "optimized_exec_error": 2,
        "optimize_exception": 3,
        "executor_mismatch": 4,
        "executor_order_mismatch": 5,
        "executor_crash": 6,
    }
    findings.sort(key=lambda f: (severity.get(f.kind, 99), f.engine, f.culprit_rule or ""))

    print(
        f"Opt+Executor diff fuzz finished in {elapsed:.2f}s (seed={args.seed}, cases={args.cases})"
    )
    print(f"Executed per engine: {counts}")
    print(f"Skipped  per engine: {skipped}")
    print(f"Unique findings: {len(findings)}")
    for idx, f in enumerate(findings, start=1):
        print(
            f"\n=== Finding #{idx} [{f.kind}] engine={f.engine} dialect={f.dialect} "
            f"family={f.family} culprit={f.culprit_rule} ==="
        )
        print(f"  DETAIL  : {f.detail}")
        print(f"  ORIG SQL: {f.original_sql}")
        if f.optimized_sql:
            print(f"  OPT  SQL: {f.optimized_sql}")
        if f.pre_rule_sql and f.pre_rule_sql != f.original_sql:
            print(f"  PRE-RULE: {f.pre_rule_sql}")
        if f.post_rule_sql and f.post_rule_sql != f.optimized_sql:
            print(f"  POST-RUL: {f.post_rule_sql}")
        if f.original_rows is not None:
            print(f"  ORIG RES ({len(f.original_rows)} rows): {f.original_rows[:8]}")
        if f.optimized_rows is not None:
            print(f"  OPT  RES ({len(f.optimized_rows)} rows): {f.optimized_rows[:8]}")
    return 1 if findings else 0


if __name__ == "__main__":
    sys.exit(main())
