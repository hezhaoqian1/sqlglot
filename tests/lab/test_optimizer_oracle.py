from __future__ import annotations

import argparse
import collections
import dataclasses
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

SQLITE_SCHEMA: dict[str, dict[str, str]] = {
    "t1": {"id": "INT", "grp": "INT", "val": "INT", "label": "VARCHAR", "flag": "INT"},
    "t2": {"id": "INT", "grp": "INT", "score": "INT", "tag": "VARCHAR"},
    "t3": {"id": "INT", "ref_id": "INT", "weight": "INT", "active": "INT"},
    "empty_t": {"id": "INT", "grp": "INT", "val": "INT", "label": "VARCHAR"},
    "all_null_t": {"id": "INT", "grp": "INT", "val": "INT", "label": "VARCHAR"},
}

DUCKDB_SCHEMA: dict[str, dict[str, str]] = {
    **SQLITE_SCHEMA,
    "nested_t": {"id": "INT", "grp": "INT", "arr": "ARRAY<INT>"},
}

SQLITE_OPT_SCHEMA: dict[str, object] = dict(SQLITE_SCHEMA)
DUCKDB_OPT_SCHEMA: dict[str, object] = dict(DUCKDB_SCHEMA)

T1_ROWS: tuple[tuple[Any, ...], ...] = (
    (1, 1, 10, "a", 1),
    (1, 1, 10, "a", 1),  # exact duplicate
    (2, 1, 0, "", 0),  # zero + empty string
    (3, 1, -5, "b", 1),  # negative int
    (4, 2, None, "a", 0),  # NULL val
    (5, None, 20, None, None),  # NULL grp, label, flag
    (None, 2, 15, " ", 1),  # NULL id, whitespace label
    (None, None, None, None, None),  # all-NULL row
    (6, 3, -1, "ab", 0),  # unmatched id & grp
)

T2_ROWS: tuple[tuple[Any, ...], ...] = (
    (1, 1, 100, "a"),
    (1, 1, 200, "b"),  # duplicate key -> 1-to-many
    (2, 1, 0, ""),  # zero score + empty tag
    (3, 2, -10, None),  # negative score + NULL tag
    (4, 2, None, "a"),  # NULL score
    (None, 1, 50, "c"),  # NULL id
    (7, 4, 30, "z"),  # unmatched id=7, grp=4
)

T3_ROWS: tuple[tuple[Any, ...], ...] = (
    (1, 1, 5, 1),
    (2, 1, -2, 0),
    (3, 2, 0, 1),
    (4, None, 10, 1),
    (5, 7, None, None),
    (None, 3, 1, 0),
)

EMPTY_ROWS: tuple[tuple[Any, ...], ...] = ()

ALL_NULL_ROWS: tuple[tuple[Any, ...], ...] = (
    (None, None, None, None),
    (None, None, None, None),
)

NESTED_ROWS: tuple[tuple[Any, ...], ...] = (
    (1, 1, [1, 2, None]),
    (2, 1, []),
    (3, 2, None),
    (4, 2, [0, -1]),
)

TABLE_DATA: dict[str, tuple[tuple[Any, ...], ...]] = {
    "t1": T1_ROWS,
    "t2": T2_ROWS,
    "t3": T3_ROWS,
    "empty_t": EMPTY_ROWS,
    "all_null_t": ALL_NULL_ROWS,
}


def has_duckdb() -> bool:
    return importlib.util.find_spec("duckdb") is not None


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
        return (2, round(fv, 9))
    if isinstance(v, list):
        return (6, tuple(_canon_val(x, coerce_bool=coerce_bool) for x in v))
    return (3, str(v))


def _canon_rows(rows: Sequence[Sequence[Any]], coerce_bool: bool = False) -> list[tuple[Any, ...]]:
    return [tuple(_canon_val(v, coerce_bool=coerce_bool) for v in row) for row in rows]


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


def has_top_level_order_by(sql: str, dialect: str) -> bool:
    try:
        tree = sqlglot.parse_one(sql, read=dialect)
    except Exception:
        return False
    return tree.args.get("order") is not None


class SQLiteRunner:
    def __init__(self) -> None:
        self.conn = sqlite3.connect(":memory:")
        self._load_tables()

    def _load_tables(self) -> None:
        cur = self.conn.cursor()
        for table, cols in SQLITE_SCHEMA.items():
            col_defs = ", ".join(f"{c} {t}" for c, t in cols.items())
            cur.execute(f"CREATE TABLE {table} ({col_defs})")
            rows = TABLE_DATA[table]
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
        for table, cols in SQLITE_SCHEMA.items():
            col_defs = ", ".join(f"{c} {t}" for c, t in cols.items())
            self.conn.execute(f"CREATE TABLE {table} ({col_defs})")
            rows = TABLE_DATA[table]
            if rows:
                placeholders = ", ".join("?" for _ in cols)
                self.conn.executemany(f"INSERT INTO {table} VALUES ({placeholders})", rows)
        self.conn.execute("CREATE TABLE nested_t (id INT, grp INT, arr INT[])")
        self.conn.executemany("INSERT INTO nested_t VALUES (?, ?, ?)", NESTED_ROWS)

    def execute(self, sql: str) -> list[tuple[Any, ...]]:
        return list(self.conn.execute(sql).fetchall())

    def close(self) -> None:
        self.conn.close()


def build_executor_tables() -> dict[str, ExecutorTable]:
    tables: dict[str, ExecutorTable] = {}
    for name, cols in SQLITE_SCHEMA.items():
        tables[name] = ExecutorTable(columns=tuple(cols.keys()), rows=list(TABLE_DATA[name]))
    return tables


def run_sqlglot_executor(sql: str, tables: dict[str, ExecutorTable]) -> list[tuple[Any, ...]]:
    table = sqlglot_execute(sql, schema=SQLITE_SCHEMA, tables=tables)
    return [tuple(row) for row in table.rows]


@dataclasses.dataclass
class OracleDivergence:
    engine: str
    dialect: str
    original_sql: str
    optimized_sql: str
    ordered: bool
    reason: str
    original_rows: list[tuple[Any, ...]] | None
    optimized_rows: list[tuple[Any, ...]] | None
    culprit_rule: str | None = None


def bisect_optimizer_rule(
    sql: str,
    schema: dict[str, object],
    dialect: str,
    run_fn: Callable[[str], list[tuple[Any, ...]]],
    expected_rows: list[tuple[Any, ...]],
    ordered: bool,
) -> str | None:
    for idx in range(1, len(RULES) + 1):
        prefix_rules = RULES[:idx]
        rule_name = getattr(RULES[idx - 1], "__name__", repr(RULES[idx - 1]))
        try:
            opt_sql = optimize(sql, schema=schema, dialect=dialect, rules=prefix_rules).sql(
                dialect=dialect
            )
            rows = run_fn(opt_sql)
        except Exception as exc:
            return f"{rule_name} (error: {type(exc).__name__}: {exc})"
        if not results_equal(expected_rows, rows, ordered=ordered):
            return rule_name
    return None


def check_optimizer_equivalence(
    sql: str,
    engine: str,
    dialect: str,
    schema: dict[str, object],
    run_fn: Callable[[str], list[tuple[Any, ...]]],
    bisect: bool = False,
    allow_orig_error: bool = True,
) -> OracleDivergence | None:
    try:
        orig_rows = run_fn(sql)
    except Exception as exc:
        if not allow_orig_error:
            return OracleDivergence(
                engine=engine,
                dialect=dialect,
                original_sql=sql,
                optimized_sql="",
                ordered=has_top_level_order_by(sql, dialect),
                reason=f"orig_exec_error: {type(exc).__name__}: {exc}",
                original_rows=None,
                optimized_rows=None,
                culprit_rule=None,
            )
        # Input query itself is not valid/executable on this engine; skip
        return None

    ordered = has_top_level_order_by(sql, dialect)

    try:
        opt_expr = optimize(sql, schema=schema, dialect=dialect)
        opt_sql = opt_expr.sql(dialect=dialect)
    except Exception as exc:
        return OracleDivergence(
            engine=engine,
            dialect=dialect,
            original_sql=sql,
            optimized_sql="",
            ordered=ordered,
            reason=f"optimize_exception: {type(exc).__name__}: {exc}",
            original_rows=orig_rows,
            optimized_rows=None,
            culprit_rule=bisect_optimizer_rule(sql, schema, dialect, run_fn, orig_rows, ordered)
            if bisect
            else None,
        )

    try:
        opt_rows = run_fn(opt_sql)
    except Exception as exc:
        return OracleDivergence(
            engine=engine,
            dialect=dialect,
            original_sql=sql,
            optimized_sql=opt_sql,
            ordered=ordered,
            reason=f"optimized_exec_error: {type(exc).__name__}: {exc}",
            original_rows=orig_rows,
            optimized_rows=None,
            culprit_rule=bisect_optimizer_rule(sql, schema, dialect, run_fn, orig_rows, ordered)
            if bisect
            else None,
        )

    if not results_equal(orig_rows, opt_rows, ordered=ordered):
        return OracleDivergence(
            engine=engine,
            dialect=dialect,
            original_sql=sql,
            optimized_sql=opt_sql,
            ordered=ordered,
            reason="result_mismatch",
            original_rows=orig_rows,
            optimized_rows=opt_rows,
            culprit_rule=bisect_optimizer_rule(sql, schema, dialect, run_fn, orig_rows, ordered)
            if bisect
            else None,
        )

    return None


def minimize_divergence(
    sql: str,
    engine: str,
    dialect: str,
    schema: dict[str, object],
    run_fn: Callable[[str], list[tuple[Any, ...]]],
    max_steps: int = 40,
) -> str:
    initial = check_optimizer_equivalence(sql, engine, dialect, schema, run_fn, bisect=False)
    if initial is None:
        return sql
    target_reason = initial.reason.split(":", 1)[0]
    current = sql

    for _ in range(max_steps):
        try:
            root = sqlglot.parse_one(current, read=dialect)
        except Exception:
            break

        candidates: list[str] = []
        if isinstance(root, exp.Select):
            for clause in ("qualify", "having", "order", "limit", "offset", "distinct", "where"):
                if root.args.get(clause) is not None:
                    copy = root.copy()
                    copy.set(clause, None)
                    candidates.append(copy.sql(dialect=dialect))

            exprs = list(root.expressions)
            if len(exprs) > 1:
                for i in range(len(exprs)):
                    copy = root.copy()
                    copy.set("expressions", [e for j, e in enumerate(copy.expressions) if j != i])
                    candidates.append(copy.sql(dialect=dialect))

        for bin_op in root.find_all(exp.And, exp.Or):
            for side in (bin_op.this, bin_op.expression):
                if side is not None:
                    copy = root.copy()
                    for target in copy.find_all(type(bin_op)):
                        if target == bin_op:
                            target.replace(side.copy())
                            candidates.append(copy.sql(dialect=dialect))
                            break

        seen: set[str] = {current}
        shorter: list[str] = []
        for c in candidates:
            if c not in seen and len(c) < len(current):
                seen.add(c)
                shorter.append(c)
        shorter.sort(key=len)

        improved = False
        for cand in shorter:
            div = check_optimizer_equivalence(cand, engine, dialect, schema, run_fn, bisect=False)
            if div is not None and div.reason.split(":", 1)[0] == target_reason:
                current = cand
                improved = True
                break
        if not improved:
            break

    return current


class AdversarialQueryGenerator:
    """Generates semantically rich, valid SQL queries designed to stress optimizer rules."""

    def __init__(self, rng: random.Random, dialect: str = "sqlite") -> None:
        self.rng = rng
        self.dialect = dialect

    def _num_col(self, alias: str, table: str) -> str:
        cols = {
            "t1": ("id", "grp", "val", "flag"),
            "t2": ("id", "grp", "score"),
            "t3": ("id", "ref_id", "weight", "active"),
            "empty_t": ("id", "grp", "val"),
            "all_null_t": ("id", "grp", "val"),
        }[table]
        return f"{alias}.{self.rng.choice(cols)}"

    def _str_col(self, alias: str, table: str) -> str:
        col = {"t1": "label", "t2": "tag", "empty_t": "label", "all_null_t": "label"}.get(
            table, "label"
        )
        return f"{alias}.{col}"

    def _pred(self, alias: str, table: str, depth: int = 0) -> str:
        col = self._num_col(alias, table)
        if depth >= 2:
            op = self.rng.choice(("=", "<>", ">", "<=", "IS NULL", "IS NOT NULL"))
            if op in {"IS NULL", "IS NOT NULL"}:
                return f"{col} {op}"
            return f"{col} {op} {self.rng.choice((-5, 0, 1, 2, 10))}"

        kind = self.rng.randint(0, 11)
        if kind == 0:
            op = self.rng.choice(("=", "<>", ">", ">=", "<", "<="))
            return f"{col} {op} {self.rng.choice((-5, 0, 1, 2, 10, 20))}"
        if kind == 1:
            return f"{col} IS NULL" if self.rng.random() < 0.5 else f"{col} IS NOT NULL"
        if kind == 2:
            neg = "NOT " if self.rng.random() < 0.5 else ""
            vals = self.rng.choice(("1, 2", "1, NULL", "0, -5, NULL", "NULL", "10, 20, -1"))
            return f"{col} {neg}IN ({vals})"
        if kind == 3:
            neg = "NOT " if self.rng.random() < 0.4 else ""
            lo, hi = self.rng.choice(((-5, 5), (0, 10), (1, 2), (10, 0)))
            return f"{col} {neg}BETWEEN {lo} AND {hi}"
        if kind == 4:
            # Classic 3VL traps!
            return self.rng.choice(
                (
                    f"({col} > 0 OR {col} <= 0)",
                    f"({col} = {col})",
                    f"({col} <> {col})",
                    f"COALESCE({col}, 0) = 0",
                    f"NULLIF({col}, 0) IS NULL",
                )
            )
        if kind == 5:
            return (
                f"CASE WHEN {col} IS NULL THEN 1 "
                f"WHEN {col} > 0 THEN 2 ELSE 0 END = {self.rng.choice((0, 1, 2))}"
            )
        if kind == 6 and table in {"t1", "t2", "empty_t", "all_null_t"}:
            sc = self._str_col(alias, table)
            return self.rng.choice(
                (
                    f"{sc} = ''",
                    f"{sc} <> 'a'",
                    f"{sc} IS NULL",
                    f"COALESCE({sc}, '') = ''",
                    f"{sc} LIKE 'a%'",
                )
            )
        if kind in {7, 8}:
            left = self._pred(alias, table, depth + 1)
            right = self._pred(alias, table, depth + 1)
            op = self.rng.choice(("AND", "OR"))
            return f"({left} {op} {right})"
        if kind == 9:
            inner = self._pred(alias, table, depth + 1)
            return f"NOT ({inner})"
        if kind == 10:
            return self.rng.choice(("1 = 1", "1 = 0", f"{col} = NULL", f"NOT ({col} = NULL)"))
        return f"COALESCE({col}, -1) >= 0"

    def gen_3vl_query(self) -> str:
        tbl = self.rng.choice(("t1", "t2", "empty_t", "all_null_t"))
        dist = "DISTINCT " if self.rng.random() < 0.35 else ""
        c1 = self._num_col("a", tbl)
        c2 = self._num_col("a", tbl)
        pred = self._pred("a", tbl)
        return (
            f"SELECT {dist}a.id, COALESCE({c1}, -999) AS c1, "
            f"CASE WHEN {c2} IS NULL THEN -1 ELSE {c2} END AS c2 "
            f"FROM {tbl} AS a WHERE {pred}"
        )

    def gen_join_query(self) -> str:
        right_tbl = self.rng.choice(("t2", "t3", "empty_t", "all_null_t"))
        join1 = self.rng.choice(("INNER JOIN", "LEFT JOIN", "CROSS JOIN"))
        if join1 == "CROSS JOIN":
            on1 = ""
        else:
            extra_on = f" AND {self._pred('b', right_tbl, 1)}" if self.rng.random() < 0.5 else ""
            on1 = f" ON a.id = b.id{extra_on}"

        join2_clause = ""
        if self.rng.random() < 0.55:
            join2 = self.rng.choice(("INNER JOIN", "LEFT JOIN"))
            key_ref = self.rng.choice(("a.id", "b.id"))
            extra2 = f" AND {self._pred('c', 't3', 1)}" if self.rng.random() < 0.4 else ""
            join2_clause = f" {join2} t3 AS c ON {key_ref} = c.ref_id{extra2}"

        where_parts: list[str] = []
        if self.rng.random() < 0.65:
            where_parts.append(self._pred("a", "t1", 1))
        if self.rng.random() < 0.65:
            where_parts.append(self._pred("b", right_tbl, 1))
        if join2_clause and self.rng.random() < 0.4:
            where_parts.append(self._pred("c", "t3", 1))
        where_sql = (
            (" WHERE " + self.rng.choice((" AND ", " OR ")).join(where_parts))
            if where_parts
            else ""
        )

        b_val = "b.score" if right_tbl == "t2" else ("b.weight" if right_tbl == "t3" else "b.val")
        dist = "DISTINCT " if self.rng.random() < 0.25 else ""
        return (
            f"SELECT {dist}a.id, a.val, {b_val} AS b_val "
            f"FROM t1 AS a {join1} {right_tbl} AS b{on1}{join2_clause}{where_sql}"
        )

    def gen_subquery_query(self) -> str:
        variant = self.rng.randint(0, 6)
        sub_tbl = self.rng.choice(("t2", "t3", "empty_t", "all_null_t"))
        if variant == 0:
            # Correlated EXISTS / NOT EXISTS
            neg = "NOT " if self.rng.random() < 0.5 else ""
            extra = self._pred("b", sub_tbl, 1)
            comb = self.rng.choice(("AND", "OR"))
            outer_p = self._pred("a", "t1", 1)
            return (
                f"SELECT a.id, a.val FROM t1 AS a "
                f"WHERE {outer_p} {comb} {neg}EXISTS ("
                f"SELECT 1 FROM {sub_tbl} AS b WHERE b.id = a.id AND {extra})"
            )
        if variant == 1:
            # Uncorrelated IN / NOT IN with possible NULLs or empty set
            neg = "NOT " if self.rng.random() < 0.6 else ""
            sub_col = (
                "b.id" if self.rng.random() < 0.5 else ("b.grp" if sub_tbl != "t3" else "b.ref_id")
            )
            return (
                f"SELECT a.id, a.grp, a.val FROM t1 AS a "
                f"WHERE a.id {neg}IN (SELECT {sub_col} FROM {sub_tbl} AS b WHERE {self._pred('b', sub_tbl, 1)})"
            )
        if variant == 2:
            # Correlated scalar aggregate subquery in SELECT (COUNT bug / NULL bug!)
            agg = self.rng.choice(
                ("COUNT(*)", "COUNT(b.id)", "MAX(b.id)", "MIN(b.id)", "SUM(b.id)")
            )
            return (
                f"SELECT a.id, a.val, "
                f"(SELECT {agg} FROM {sub_tbl} AS b WHERE b.id = a.id) AS sub_agg "
                f"FROM t1 AS a WHERE {self._pred('a', 't1', 1)}"
            )
        if variant == 3:
            # Correlated scalar aggregate subquery in WHERE!
            agg = self.rng.choice(("COUNT(*)", "MAX(b.score)", "COALESCE(SUM(b.score), 0)"))
            op = self.rng.choice(("=", ">", ">=", "<="))
            rhs = self.rng.choice(("0", "1", "a.val", "50"))
            return (
                f"SELECT a.id, a.grp, a.val FROM t1 AS a "
                f"WHERE (SELECT {agg} FROM t2 AS b WHERE b.grp = a.grp) {op} {rhs}"
            )
        if variant == 4:
            # EXISTS inside CASE WHEN
            return (
                f"SELECT a.id, "
                f"CASE WHEN EXISTS (SELECT 1 FROM {sub_tbl} AS b WHERE b.id = a.id) THEN 1 ELSE 0 END AS has_match "
                f"FROM t1 AS a"
            )
        if variant == 5:
            # Derived table with GROUP BY + LEFT JOIN + outer WHERE
            return (
                f"SELECT a.id, d.cnt, d.max_s FROM t1 AS a "
                f"LEFT JOIN ("
                f"SELECT b.id, COUNT(*) AS cnt, MAX(b.score) AS max_s "
                f"FROM t2 AS b WHERE {self._pred('b', 't2', 1)} GROUP BY b.id"
                f") AS d ON a.id = d.id "
                f"WHERE {self._pred('a', 't1', 1)} OR d.cnt IS NULL"
            )
        # Correlated IN with OR
        return (
            "SELECT a.id, a.val FROM t1 AS a "
            "WHERE a.grp IN (SELECT b.grp FROM t2 AS b WHERE b.score > 0) "
            "OR a.val IS NULL"
        )

    def gen_aggregate_query(self) -> str:
        tbl = self.rng.choice(("t1", "t2", "empty_t", "all_null_t"))
        val_col = "score" if tbl == "t2" else "val"
        if self.rng.random() < 0.35:
            # Ungrouped aggregate (critical on empty_t and WHERE 1=0!)
            where_cond = self.rng.choice(("1 = 0", self._pred("a", tbl, 1)))
            having_sql = (
                self.rng.choice(
                    (
                        " HAVING COUNT(*) = 0",
                        " HAVING COUNT(*) >= 0",
                        " HAVING SUM(a." + val_col + ") IS NULL",
                    )
                )
                if self.rng.random() < 0.5
                else ""
            )
            return (
                f"SELECT COUNT(*) AS cnt, COUNT(a.{val_col}) AS cnt_v, "
                f"SUM(a.{val_col}) AS s, MIN(a.{val_col}) AS mn, MAX(a.{val_col}) AS mx "
                f"FROM {tbl} AS a WHERE {where_cond}{having_sql}"
            )
        having = self.rng.choice(
            (
                "",
                " HAVING COUNT(*) >= 1",
                " HAVING COUNT(*) > 1",
                f" HAVING SUM(a.{val_col}) IS NULL OR SUM(a.{val_col}) >= 0",
                " HAVING COUNT(DISTINCT a.id) >= 0",
            )
        )
        return (
            f"SELECT a.grp, COUNT(*) AS cnt, COUNT(DISTINCT a.id) AS d_cnt, "
            f"SUM(a.{val_col}) AS s, COALESCE(MAX(a.{val_col}), -1) AS mx "
            f"FROM {tbl} AS a WHERE {self._pred('a', tbl, 1)} "
            f"GROUP BY a.grp{having}"
        )

    def gen_setop_query(self) -> str:
        op = self.rng.choice(("UNION", "UNION ALL", "EXCEPT", "INTERSECT"))
        t_left = self.rng.choice(("t1", "t2", "empty_t", "all_null_t"))
        t_right = self.rng.choice(("t1", "t2", "empty_t", "all_null_t"))
        q1 = f"SELECT a.id, a.grp FROM {t_left} AS a WHERE {self._pred('a', t_left, 1)}"
        q2 = f"SELECT b.id, b.grp FROM {t_right} AS b WHERE {self._pred('b', t_right, 1)}"
        if self.rng.random() < 0.4:
            return f"SELECT u.id, u.grp FROM ({q1} {op} {q2}) AS u WHERE u.id IS NOT NULL OR u.grp IS NULL"
        return f"{q1} {op} {q2}"

    def gen_cte_query(self) -> str:
        unused = "unused_cte AS (SELECT id, val FROM empty_t), " if self.rng.random() < 0.4 else ""
        return (
            f"WITH {unused}"
            f"c1 AS (SELECT id, grp, COALESCE(val, 0) AS v FROM t1 WHERE {self._pred('t1', 't1', 1)}), "
            f"c2 AS (SELECT grp, SUM(v) AS sv, COUNT(*) AS cnt FROM c1 GROUP BY grp) "
            f"SELECT c1.id, c1.grp, c1.v, c2.sv, c2.cnt "
            f"FROM c1 LEFT JOIN c2 ON c1.grp = c2.grp "
            f"WHERE c2.cnt IS NULL OR c2.sv >= 0"
        )

    def gen_distinct_limit_query(self) -> str:
        dist = "DISTINCT " if self.rng.random() < 0.5 else ""
        limit = self.rng.choice((0, 2, 5, 20))
        offset = self.rng.choice((0, 1, 3, 15))
        return (
            f"SELECT {dist}a.id, a.grp, a.val, a.label "
            f"FROM t1 AS a WHERE {self._pred('a', 't1', 1)} "
            f"ORDER BY a.id ASC, a.grp ASC, a.val ASC, a.label ASC "
            f"LIMIT {limit} OFFSET {offset}"
        )

    # --- DuckDB-specific families ---

    def gen_duckdb_right_full_join_query(self) -> str:
        join_type = self.rng.choice(("RIGHT JOIN", "FULL OUTER JOIN"))
        right_tbl = self.rng.choice(("t2", "empty_t", "all_null_t"))
        b_col = "b.score" if right_tbl == "t2" else "b.val"
        on_extra = f" AND {self._pred('b', right_tbl, 1)}" if self.rng.random() < 0.45 else ""
        where_sql = ""
        if self.rng.random() < 0.65:
            where_sql = " WHERE " + self.rng.choice(
                (
                    f"a.id IS NULL OR {b_col} IS NULL",
                    f"COALESCE(a.val, {b_col}, -1) >= 0",
                    self._pred("a", "t1", 1),
                    self._pred("b", right_tbl, 1),
                )
            )
        return (
            f"SELECT a.id AS aid, b.id AS bid, a.val, {b_col} AS b_val "
            f"FROM t1 AS a {join_type} {right_tbl} AS b "
            f"ON a.id = b.id{on_extra}{where_sql}"
        )

    def gen_duckdb_grouping_sets_query(self) -> str:
        mode = self.rng.choice(
            (
                "ROLLUP(a.grp, a.flag)",
                "CUBE(a.grp, a.flag)",
                "GROUPING SETS ((a.grp, a.flag), (a.grp), ())",
            )
        )
        having = self.rng.choice(("", " HAVING COUNT(*) >= 1", " HAVING SUM(a.val) IS NOT NULL"))
        return (
            f"SELECT a.grp, a.flag, COUNT(*) AS cnt, SUM(a.val) AS s "
            f"FROM t1 AS a WHERE {self._pred('a', 't1', 1)} "
            f"GROUP BY {mode}{having}"
        )

    def gen_duckdb_unnest_query(self) -> str:
        variant = self.rng.randint(0, 2)
        if variant == 0:
            return (
                "SELECT n.id, n.grp, u.elem "
                "FROM nested_t AS n, UNNEST(n.arr) AS u(elem) "
                "WHERE u.elem IS NULL OR u.elem >= 0"
            )
        if variant == 1:
            return (
                "SELECT n.id, u.elem, t2.score "
                "FROM nested_t AS n "
                "LEFT JOIN UNNEST(n.arr) AS u(elem) ON TRUE "
                "LEFT JOIN t2 ON u.elem = t2.id"
            )
        return (
            "SELECT n.grp, COUNT(*) AS cnt, SUM(u.elem) AS s "
            "FROM nested_t AS n "
            "CROSS JOIN UNNEST(n.arr) AS u(elem) "
            "GROUP BY n.grp"
        )

    def gen_duckdb_qualify_query(self) -> str:
        return (
            f"SELECT a.id, a.grp, a.val, "
            f"ROW_NUMBER() OVER (PARTITION BY a.grp ORDER BY a.id ASC NULLS LAST, a.val ASC NULLS LAST, a.label ASC NULLS LAST) AS rn, "
            f"SUM(a.val) OVER (PARTITION BY a.grp) AS grp_sum "
            f"FROM t1 AS a WHERE {self._pred('a', 't1', 1)} "
            f"QUALIFY rn <= {self.rng.choice((1, 2))}"
        )

    def generate(self, include_duckdb_only: bool = False) -> str:
        gens: list[Callable[[], str]] = [
            self.gen_3vl_query,
            self.gen_join_query,
            self.gen_subquery_query,
            self.gen_aggregate_query,
            self.gen_setop_query,
            self.gen_cte_query,
            self.gen_distinct_limit_query,
        ]
        if include_duckdb_only:
            gens.extend(
                (
                    self.gen_duckdb_right_full_join_query,
                    self.gen_duckdb_grouping_sets_query,
                    self.gen_duckdb_unnest_query,
                    self.gen_duckdb_qualify_query,
                )
            )
        return self.rng.choice(gens)()


# Curated deterministic regression/coverage queries verified across engines
CURATED_PORTABLE_QUERIES: tuple[str, ...] = (
    # 3VL predicates & NULL edge cases
    "SELECT id, val FROM t1 WHERE (val > 0 OR val <= 0) AND label IS NOT NULL",
    "SELECT id, val FROM t1 WHERE NOT (val = 10 OR label IS NULL)",
    "SELECT id, val FROM t1 WHERE COALESCE(val, 0) = 0 OR NULLIF(val, -5) IS NULL",
    "SELECT id, CASE WHEN val IS NULL THEN -1 WHEN val > 0 THEN 1 ELSE 0 END AS sign FROM t1",
    # Joins & outer joins with NULLs and empty tables
    "SELECT a.id, a.val, b.score FROM t1 AS a LEFT JOIN t2 AS b ON a.id = b.id AND b.score > 0 WHERE b.score IS NULL",
    "SELECT a.id, a.val, b.val AS bval FROM t1 AS a LEFT JOIN empty_t AS b ON a.id = b.id",
    "SELECT a.id, b.score, c.weight FROM t1 AS a LEFT JOIN t2 AS b ON a.id = b.id LEFT JOIN t3 AS c ON b.id = c.ref_id",
    "SELECT DISTINCT a.id, b.tag FROM t1 AS a INNER JOIN t2 AS b ON a.grp = b.grp WHERE a.val IS NOT NULL",
    # Correlated & uncorrelated subqueries
    "SELECT a.id, a.val FROM t1 AS a WHERE EXISTS (SELECT 1 FROM t2 AS b WHERE b.id = a.id AND b.score >= 0)",
    "SELECT a.id, a.val FROM t1 AS a WHERE NOT EXISTS (SELECT 1 FROM empty_t AS e WHERE e.id = a.id)",
    "SELECT a.id, a.val FROM t1 AS a WHERE a.id IN (SELECT b.id FROM t2 AS b WHERE b.score > 0)",
    "SELECT a.id, (SELECT MAX(b.score) FROM t2 AS b WHERE b.id = a.id) AS mx FROM t1 AS a",
    # Aggregates, GROUP BY, HAVING, empty inputs
    "SELECT COUNT(*) AS cnt, COUNT(val) AS cnt_v, SUM(val) AS s FROM empty_t",
    "SELECT COUNT(*) AS cnt, COUNT(val) AS cnt_v, SUM(val) AS s FROM all_null_t",
    "SELECT grp, COUNT(*) AS cnt, SUM(val) AS s FROM t1 GROUP BY grp HAVING COUNT(*) >= 1",
    # Set operations
    "SELECT id, grp FROM t1 UNION SELECT id, grp FROM t2",
    "SELECT id, grp FROM t1 UNION ALL SELECT id, grp FROM empty_t",
    "SELECT id, grp FROM t1 EXCEPT SELECT id, grp FROM t2",
    "SELECT id, grp FROM t1 INTERSECT SELECT id, grp FROM t2",
    # CTEs + derived tables + deterministic ORDER BY / LIMIT / OFFSET
    (
        "WITH c1 AS (SELECT id, grp, COALESCE(val, 0) AS v FROM t1 WHERE flag = 1), "
        "c2 AS (SELECT grp, SUM(v) AS sv FROM c1 GROUP BY grp) "
        "SELECT c1.id, c1.grp, c2.sv FROM c1 INNER JOIN c2 ON c1.grp = c2.grp "
        "ORDER BY c1.id ASC, c1.grp ASC, c2.sv ASC LIMIT 5 OFFSET 1"
    ),
)

CURATED_DUCKDB_QUERIES: tuple[str, ...] = (
    # RIGHT JOIN & FULL OUTER JOIN
    "SELECT a.id AS aid, b.id AS bid, a.val, b.score FROM t1 AS a RIGHT JOIN t2 AS b ON a.id = b.id",
    "SELECT a.id AS aid, b.id AS bid, COALESCE(a.val, b.score, -1) AS v FROM t1 AS a FULL OUTER JOIN t2 AS b ON a.id = b.id",
    "SELECT a.id AS aid, b.id AS bid FROM t1 AS a FULL OUTER JOIN empty_t AS b ON a.id = b.id",
    # ROLLUP, CUBE, GROUPING SETS
    "SELECT grp, flag, COUNT(*) AS cnt, SUM(val) AS s FROM t1 GROUP BY ROLLUP(grp, flag)",
    "SELECT grp, flag, COUNT(*) AS cnt, SUM(val) AS s FROM t1 GROUP BY CUBE(grp, flag)",
    "SELECT grp, flag, COUNT(*) AS cnt, SUM(val) AS s FROM t1 GROUP BY GROUPING SETS ((grp, flag), (grp), ())",
    # UNNEST
    "SELECT n.id, u.elem FROM nested_t AS n CROSS JOIN UNNEST(n.arr) AS u(elem)",
    "SELECT n.id, u.elem, t2.score FROM nested_t AS n LEFT JOIN UNNEST(n.arr) AS u(elem) ON TRUE LEFT JOIN t2 ON u.elem = t2.id",
    # Window + QUALIFY
    (
        "SELECT id, grp, val, "
        "ROW_NUMBER() OVER (PARTITION BY grp ORDER BY id ASC NULLS LAST, val ASC NULLS LAST, label ASC NULLS LAST) AS rn "
        "FROM t1 QUALIFY rn = 1"
    ),
)

CURATED_EXECUTOR_QUERIES: tuple[str, ...] = (
    "SELECT id, val FROM t1 WHERE val > 0 AND label IS NOT NULL",
    "SELECT id, COALESCE(val, 0) AS v FROM t1 WHERE flag = 1",
    "SELECT a.id, a.val, b.score FROM t1 AS a INNER JOIN t2 AS b ON a.id = b.id",
    "SELECT a.id, a.val, b.score FROM t1 AS a LEFT JOIN t2 AS b ON a.id = b.id WHERE b.score IS NULL",
    "SELECT a.id, a.val FROM t1 AS a WHERE EXISTS (SELECT 1 FROM t2 AS b WHERE b.id = a.id)",
    "SELECT grp, COUNT(*) AS cnt, SUM(val) AS s FROM t1 GROUP BY grp HAVING COUNT(*) >= 1",
    "SELECT id, grp FROM t1 UNION SELECT id, grp FROM t2",
    "SELECT id, grp FROM t1 UNION ALL SELECT id, grp FROM t2",
    "SELECT id, grp FROM t1 INTERSECT SELECT id, grp FROM t2",
    "SELECT id, grp FROM t1 EXCEPT SELECT id, grp FROM t2",
    (
        "WITH c1 AS (SELECT id, grp, val FROM t1 WHERE val IS NOT NULL) "
        "SELECT c1.id, c1.val, t2.score FROM c1 LEFT JOIN t2 ON c1.id = t2.id"
    ),
)


class TestOptimizerOracle(unittest.TestCase):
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

    def test_curated_sqlite_optimizer_equivalence(self) -> None:
        for sql in CURATED_PORTABLE_QUERIES:
            with self.subTest(sql=sql):
                div = check_optimizer_equivalence(
                    sql=sql,
                    engine="sqlite",
                    dialect="sqlite",
                    schema=SQLITE_OPT_SCHEMA,
                    run_fn=self.sqlite_runner.execute,
                    bisect=True,
                    allow_orig_error=False,
                )
                self.assertIsNone(div, msg=f"SQLite optimizer divergence: {div}")

    def test_curated_duckdb_optimizer_equivalence(self) -> None:
        if self.duckdb_runner is None:
            self.skipTest("duckdb is not installed")
        assert self.duckdb_runner is not None
        for sql in CURATED_PORTABLE_QUERIES + CURATED_DUCKDB_QUERIES:
            with self.subTest(sql=sql):
                div = check_optimizer_equivalence(
                    sql=sql,
                    engine="duckdb",
                    dialect="duckdb",
                    schema=DUCKDB_OPT_SCHEMA,
                    run_fn=self.duckdb_runner.execute,
                    bisect=True,
                    allow_orig_error=False,
                )
                self.assertIsNone(div, msg=f"DuckDB optimizer divergence: {div}")

    def test_curated_sqlglot_executor_equivalence(self) -> None:
        for sql in CURATED_EXECUTOR_QUERIES:
            with self.subTest(sql=sql):
                ordered = has_top_level_order_by(sql, "sqlite")
                sqlite_rows = self.sqlite_runner.execute(sql)
                exec_orig_rows = run_sqlglot_executor(sql, self.executor_tables)
                opt_sql = optimize(sql, schema=SQLITE_OPT_SCHEMA, dialect="sqlite").sql(
                    dialect="sqlite"
                )
                exec_opt_rows = run_sqlglot_executor(opt_sql, self.executor_tables)

                self.assertTrue(
                    results_equal(sqlite_rows, exec_orig_rows, ordered=ordered, coerce_bool=True),
                    msg=(
                        f"Executor vs SQLite mismatch for: {sql}\n"
                        f"SQLite  : {sqlite_rows}\n"
                        f"Executor: {exec_orig_rows}"
                    ),
                )
                self.assertTrue(
                    results_equal(exec_orig_rows, exec_opt_rows, ordered=ordered, coerce_bool=True),
                    msg=(
                        f"Executor orig vs opt mismatch for: {sql}\n"
                        f"Opt SQL : {opt_sql}\n"
                        f"Orig    : {exec_orig_rows}\n"
                        f"Opt     : {exec_opt_rows}"
                    ),
                )

    def test_allow_orig_error_false_catches_invalid_baseline_sql(self) -> None:
        div = check_optimizer_equivalence(
            sql="SELECT nonexistent_col FROM t1",
            engine="sqlite",
            dialect="sqlite",
            schema=SQLITE_OPT_SCHEMA,
            run_fn=self.sqlite_runner.execute,
            allow_orig_error=False,
        )
        self.assertIsNotNone(div)
        assert div is not None
        self.assertTrue(div.reason.startswith("orig_exec_error:"), msg=f"Got: {div.reason}")

    def test_executor_only_engine_runs_queries(self) -> None:
        counts, _skipped, _divergences = run_oracle_fuzz(
            queries=6,
            seed=42,
            engines=("executor",),
            minimize=False,
        )
        self.assertGreater(counts["executor"], 0)


def run_oracle_fuzz(
    queries: int = 300,
    seed: int = 42,
    engines: Sequence[str] = ("sqlite", "duckdb", "executor"),
    minimize: bool = True,
) -> tuple[dict[str, int], dict[str, int], list[OracleDivergence]]:
    rng = random.Random(seed)
    want_sqlite = "sqlite" in engines
    want_executor = "executor" in engines
    want_duckdb = "duckdb" in engines

    sqlite_runner = SQLiteRunner() if (want_sqlite or want_executor) else None
    duckdb_runner = DuckDBRunner() if (want_duckdb and has_duckdb()) else None
    executor_tables = build_executor_tables() if want_executor else {}

    counts: dict[str, int] = {e: 0 for e in engines}
    skipped: dict[str, int] = {e: 0 for e in engines}
    divergences: list[OracleDivergence] = []
    seen_keys: set[tuple[str, str, str | None, str]] = set()

    gen_portable = AdversarialQueryGenerator(rng, dialect="sqlite")
    gen_duckdb = AdversarialQueryGenerator(rng, dialect="duckdb")

    try:
        for idx in range(queries):
            # 1 & 2. Portable SQLite / sqlglot.executor differential checks (decoupled!)
            if sqlite_runner is not None and (want_sqlite or want_executor):
                sql = gen_portable.generate(include_duckdb_only=False)
                sqlite_rows: list[tuple[Any, ...]] | None
                try:
                    sqlite_rows = sqlite_runner.execute(sql)
                except Exception:
                    sqlite_rows = None

                if want_sqlite:
                    if sqlite_rows is None:
                        skipped["sqlite"] += 1
                    else:
                        counts["sqlite"] += 1
                        div = check_optimizer_equivalence(
                            sql=sql,
                            engine="sqlite",
                            dialect="sqlite",
                            schema=SQLITE_OPT_SCHEMA,
                            run_fn=sqlite_runner.execute,
                            bisect=True,
                            allow_orig_error=False,
                        )
                        if div is not None:
                            min_sql = (
                                minimize_divergence(
                                    sql,
                                    "sqlite",
                                    "sqlite",
                                    SQLITE_OPT_SCHEMA,
                                    sqlite_runner.execute,
                                )
                                if minimize
                                else sql
                            )
                            min_div = (
                                check_optimizer_equivalence(
                                    min_sql,
                                    "sqlite",
                                    "sqlite",
                                    SQLITE_OPT_SCHEMA,
                                    sqlite_runner.execute,
                                    bisect=True,
                                )
                                or div
                            )
                            key = (
                                "sqlite",
                                min_div.reason.split(":", 1)[0],
                                min_div.culprit_rule,
                                min_div.original_sql,
                            )
                            if key not in seen_keys:
                                seen_keys.add(key)
                                divergences.append(min_div)

                if want_executor and (not want_sqlite or idx % 2 == 0):
                    if sqlite_rows is None:
                        skipped["executor"] += 1
                    else:
                        try:
                            exec_rows = run_sqlglot_executor(sql, executor_tables)
                        except Exception:
                            skipped["executor"] += 1
                        else:
                            counts["executor"] += 1
                            ordered = has_top_level_order_by(sql, "sqlite")
                            if not results_equal(
                                sqlite_rows, exec_rows, ordered=ordered, coerce_bool=True
                            ):
                                key = ("executor", "executor_vs_sqlite", None, sql)
                                if key not in seen_keys:
                                    seen_keys.add(key)
                                    divergences.append(
                                        OracleDivergence(
                                            engine="executor",
                                            dialect="sqlite",
                                            original_sql=sql,
                                            optimized_sql=optimize(
                                                sql, schema=SQLITE_OPT_SCHEMA, dialect="sqlite"
                                            ).sql(dialect="sqlite"),
                                            ordered=ordered,
                                            reason="executor_vs_sqlite_mismatch",
                                            original_rows=sqlite_rows,
                                            optimized_rows=exec_rows,
                                            culprit_rule=None,
                                        )
                                    )

            # 3. DuckDB differential check (including DuckDB-specific SQL)
            if duckdb_runner is not None:
                dsql = gen_duckdb.generate(include_duckdb_only=True)
                try:
                    _ = duckdb_runner.execute(dsql)
                except Exception:
                    skipped["duckdb"] += 1
                    continue

                counts["duckdb"] += 1
                div = check_optimizer_equivalence(
                    sql=dsql,
                    engine="duckdb",
                    dialect="duckdb",
                    schema=DUCKDB_OPT_SCHEMA,
                    run_fn=duckdb_runner.execute,
                    bisect=True,
                    allow_orig_error=False,
                )
                if div is not None:
                    min_sql = (
                        minimize_divergence(
                            dsql, "duckdb", "duckdb", DUCKDB_OPT_SCHEMA, duckdb_runner.execute
                        )
                        if minimize
                        else dsql
                    )
                    min_div = (
                        check_optimizer_equivalence(
                            min_sql,
                            "duckdb",
                            "duckdb",
                            DUCKDB_OPT_SCHEMA,
                            duckdb_runner.execute,
                            bisect=True,
                        )
                        or div
                    )
                    key = (
                        "duckdb",
                        min_div.reason.split(":", 1)[0],
                        min_div.culprit_rule,
                        min_div.original_sql,
                    )
                    if key not in seen_keys:
                        seen_keys.add(key)
                        divergences.append(min_div)
    finally:
        if sqlite_runner is not None:
            sqlite_runner.close()
        if duckdb_runner is not None:
            duckdb_runner.close()

    return counts, skipped, divergences


def _parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Differential SQLGlot optimizer semantic oracle")
    parser.add_argument("--queries", type=int, default=300, help="Queries per engine")
    parser.add_argument("--seed", type=int, default=42, help="PRNG seed")
    parser.add_argument(
        "--engines",
        type=str,
        default="sqlite,duckdb,executor",
        help="Comma-separated engines: sqlite,duckdb,executor",
    )
    parser.add_argument("--no-minimize", action="store_true", help="Disable query minimization")
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = _parse_args(argv)
    engines = tuple(e.strip() for e in args.engines.split(",") if e.strip())
    t0 = time.perf_counter()
    counts, skipped, divergences = run_oracle_fuzz(
        queries=args.queries,
        seed=args.seed,
        engines=engines,
        minimize=not args.no_minimize,
    )
    elapsed = time.perf_counter() - t0
    print(f"Optimizer oracle fuzz complete in {elapsed:.2f}s (seed={args.seed})")
    print(f"Queries executed per engine: {counts}")
    print(f"Queries skipped  per engine: {skipped}")
    print(f"Unique divergences found: {len(divergences)}")
    for idx, d in enumerate(divergences, start=1):
        print(
            f"\n--- Divergence #{idx} [{d.engine}/{d.dialect}] ({d.reason}) "
            f"culprit={d.culprit_rule} ---"
        )
        print(f"  ORIG SQL: {d.original_sql}")
        if d.optimized_sql:
            print(f"  OPT  SQL: {d.optimized_sql}")
        if d.original_rows is not None:
            print(f"  ORIG RES ({len(d.original_rows)} rows): {d.original_rows[:8]}")
        if d.optimized_rows is not None:
            print(f"  OPT  RES ({len(d.optimized_rows)} rows): {d.optimized_rows[:8]}")
    return 1 if divergences else 0


if __name__ == "__main__":
    sys.exit(main())
