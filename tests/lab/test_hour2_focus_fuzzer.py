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
from sqlglot import ErrorLevel, exp
from sqlglot.executor import execute as sqlglot_execute
from sqlglot.executor.table import Table as ExecutorTable
from sqlglot.optimizer import RULES, optimize
from tests.lab.ddmin import minimize_sql

FOCUS_DIALECTS: tuple[str, ...] = ("postgres", "mysql", "duckdb", "clickhouse")

DIRECTED_PAIRS: tuple[tuple[str, str], ...] = tuple(
    (src, dst) for src in FOCUS_DIALECTS for dst in FOCUS_DIALECTS if src != dst
)

TRACK_A_SCHEMA: dict[str, object] = {
    "a_tbl": {"id": "INT", "grp": "INT", "val": "INT", "tag": "VARCHAR"},
    "b_tbl": {"id": "INT", "grp": "INT", "score": "INT", "tag": "VARCHAR"},
    "c_tbl": {"id": "INT", "ref_id": "INT", "weight": "INT"},
    "empty_t": {"id": "INT", "grp": "INT", "val": "INT", "tag": "VARCHAR"},
}

A_ROWS: tuple[tuple[Any, ...], ...] = (
    (1, 1, 10, "x"),
    (1, 1, 10, "x"),
    (2, 1, 0, ""),
    (3, 1, -5, "y"),
    (4, 2, None, "x"),
    (5, None, 20, None),
    (None, 2, 15, " "),
    (None, None, None, None),
    (6, 3, -1, "xy"),
)

B_ROWS: tuple[tuple[Any, ...], ...] = (
    (1, 1, 100, "x"),
    (1, 1, 200, "y"),
    (2, 1, 0, ""),
    (3, 2, -10, None),
    (4, 2, None, "x"),
    (None, 1, 50, "z"),
    (7, 4, 30, "w"),
)

C_ROWS: tuple[tuple[Any, ...], ...] = (
    (1, 1, 5),
    (2, 1, -2),
    (3, 2, 0),
    (4, None, 10),
    (5, 7, None),
    (None, 3, 1),
)

EMPTY_ROWS: tuple[tuple[Any, ...], ...] = ()

TRACK_A_TABLES: dict[str, tuple[tuple[Any, ...], ...]] = {
    "a_tbl": A_ROWS,
    "b_tbl": B_ROWS,
    "c_tbl": C_ROWS,
    "empty_t": EMPTY_ROWS,
}


def _has_duckdb() -> bool:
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


def _results_equal(
    left: Sequence[Sequence[Any]],
    right: Sequence[Sequence[Any]],
    ordered: bool = False,
    coerce_bool: bool = False,
) -> bool:
    c_left = [tuple(_canon_val(v, coerce_bool=coerce_bool) for v in row) for row in left]
    c_right = [tuple(_canon_val(v, coerce_bool=coerce_bool) for v in row) for row in right]
    if ordered:
        return c_left == c_right
    return collections.Counter(c_left) == collections.Counter(c_right)


class _EngineBundle:
    def __init__(self) -> None:
        self.sqlite_conn = sqlite3.connect(":memory:")
        self._load_sqlite()
        self.duck_conn: Any = None
        if _has_duckdb():
            import duckdb

            self.duck_conn = duckdb.connect(":memory:")
            self._load_duckdb()
        self.executor_tables: dict[str, ExecutorTable] = {
            "a_tbl": ExecutorTable(columns=("id", "grp", "val", "tag"), rows=list(A_ROWS)),
            "b_tbl": ExecutorTable(columns=("id", "grp", "score", "tag"), rows=list(B_ROWS)),
            "c_tbl": ExecutorTable(columns=("id", "ref_id", "weight"), rows=list(C_ROWS)),
            "empty_t": ExecutorTable(columns=("id", "grp", "val", "tag"), rows=list(EMPTY_ROWS)),
        }

    def _load_sqlite(self) -> None:
        cur = self.sqlite_conn.cursor()
        cur.execute("CREATE TABLE a_tbl (id INT, grp INT, val INT, tag VARCHAR)")
        cur.execute("CREATE TABLE b_tbl (id INT, grp INT, score INT, tag VARCHAR)")
        cur.execute("CREATE TABLE c_tbl (id INT, ref_id INT, weight INT)")
        cur.execute("CREATE TABLE empty_t (id INT, grp INT, val INT, tag VARCHAR)")
        cur.executemany("INSERT INTO a_tbl VALUES (?, ?, ?, ?)", A_ROWS)
        cur.executemany("INSERT INTO b_tbl VALUES (?, ?, ?, ?)", B_ROWS)
        cur.executemany("INSERT INTO c_tbl VALUES (?, ?, ?)", C_ROWS)
        self.sqlite_conn.commit()

    def _load_duckdb(self) -> None:
        self.duck_conn.execute("CREATE TABLE a_tbl (id INT, grp INT, val INT, tag VARCHAR)")
        self.duck_conn.execute("CREATE TABLE b_tbl (id INT, grp INT, score INT, tag VARCHAR)")
        self.duck_conn.execute("CREATE TABLE c_tbl (id INT, ref_id INT, weight INT)")
        self.duck_conn.execute("CREATE TABLE empty_t (id INT, grp INT, val INT, tag VARCHAR)")
        self.duck_conn.executemany("INSERT INTO a_tbl VALUES (?, ?, ?, ?)", A_ROWS)
        self.duck_conn.executemany("INSERT INTO b_tbl VALUES (?, ?, ?, ?)", B_ROWS)
        self.duck_conn.executemany("INSERT INTO c_tbl VALUES (?, ?, ?)", C_ROWS)

    def run_sqlite(self, sql: str) -> list[tuple[Any, ...]]:
        return list(self.sqlite_conn.execute(sql).fetchall())

    def run_duckdb(self, sql: str) -> list[tuple[Any, ...]]:
        return list(self.duck_conn.execute(sql).fetchall())

    def run_executor(self, sql: str) -> list[tuple[Any, ...]]:
        table = sqlglot_execute(sql, schema=TRACK_A_SCHEMA, tables=self.executor_tables)
        return [tuple(r) for r in table.rows]

    def close(self) -> None:
        self.sqlite_conn.close()
        if self.duck_conn is not None:
            self.duck_conn.close()


# ============================================================================
# Track A: Nested CTE + Window Functions + OUTER JOIN Pushdown + NULL 3VL
# ============================================================================


@dataclasses.dataclass
class TrackAFinding:
    engine: str
    dialect: str
    sql: str
    optimized_sql: str
    reason: str
    culprit_rule: str | None
    orig_rows: list[tuple[Any, ...]] | None
    opt_rows: list[tuple[Any, ...]] | None


def _bisect_rules(
    sql: str,
    dialect: str,
    run_fn: Callable[[str], list[tuple[Any, ...]]],
    expected: list[tuple[Any, ...]],
    ordered: bool,
) -> str | None:
    for idx in range(1, len(RULES) + 1):
        rule_name = getattr(RULES[idx - 1], "__name__", repr(RULES[idx - 1]))
        try:
            opt_sql = optimize(sql, schema=TRACK_A_SCHEMA, dialect=dialect, rules=RULES[:idx]).sql(
                dialect=dialect
            )
            rows = run_fn(opt_sql)
        except Exception as exc:
            return f"{rule_name} ({type(exc).__name__}: {exc})"
        if not _results_equal(expected, rows, ordered=ordered):
            return rule_name
    return None


def check_track_a_query(
    sql: str,
    engine: str,
    dialect: str,
    run_fn: Callable[[str], list[tuple[Any, ...]]],
    bisect: bool = True,
    allow_orig_error: bool = True,
) -> TrackAFinding | None:
    try:
        orig_rows = run_fn(sql)
    except Exception as exc:
        if not allow_orig_error:
            return TrackAFinding(
                engine=engine,
                dialect=dialect,
                sql=sql,
                optimized_sql="",
                reason=f"orig_exec_error: {type(exc).__name__}: {exc}",
                culprit_rule=None,
                orig_rows=None,
                opt_rows=None,
            )
        return None

    ordered = sqlglot.parse_one(sql, read=dialect).args.get("order") is not None

    try:
        opt_sql = optimize(sql, schema=TRACK_A_SCHEMA, dialect=dialect).sql(dialect=dialect)
    except Exception as exc:
        return TrackAFinding(
            engine=engine,
            dialect=dialect,
            sql=sql,
            optimized_sql="",
            reason=f"optimize_error: {type(exc).__name__}: {exc}",
            culprit_rule=_bisect_rules(sql, dialect, run_fn, orig_rows, ordered)
            if bisect
            else None,
            orig_rows=orig_rows,
            opt_rows=None,
        )

    try:
        opt_rows = run_fn(opt_sql)
    except Exception as exc:
        return TrackAFinding(
            engine=engine,
            dialect=dialect,
            sql=sql,
            optimized_sql=opt_sql,
            reason=f"opt_exec_error: {type(exc).__name__}: {exc}",
            culprit_rule=_bisect_rules(sql, dialect, run_fn, orig_rows, ordered)
            if bisect
            else None,
            orig_rows=orig_rows,
            opt_rows=None,
        )

    if not _results_equal(orig_rows, opt_rows, ordered=ordered):
        return TrackAFinding(
            engine=engine,
            dialect=dialect,
            sql=sql,
            optimized_sql=opt_sql,
            reason="result_mismatch",
            culprit_rule=_bisect_rules(sql, dialect, run_fn, orig_rows, ordered)
            if bisect
            else None,
            orig_rows=orig_rows,
            opt_rows=opt_rows,
        )

    return None


class TrackAGenerator:
    """Generates nested CTE + window + OUTER JOIN + NULL 3VL stress queries."""

    def __init__(self, rng: random.Random, dialect: str = "duckdb") -> None:
        self.rng = rng
        self.dialect = dialect

    def _nulls_last(self) -> str:
        return " NULLS LAST" if self.dialect == "duckdb" else ""

    def _pred_3vl(self, col: str) -> str:
        return self.rng.choice(
            (
                f"{col} IS NULL",
                f"{col} IS NOT NULL",
                f"NOT ({col} = 10 OR {col} IS NULL)",
                f"{col} IN (1, 10, NULL)",
                f"{col} NOT IN (1, 2)",
                f"COALESCE({col}, 0) = 0",
                f"COALESCE({col}, -99) >= 0",
                f"CASE WHEN {col} IS NULL THEN 1 WHEN {col} > 0 THEN 2 ELSE NULL END IS NOT NULL",
                f"({col} > 0 OR {col} <= 0)",
                f"NOT ({col} > 5 AND {col} < 1)",
            )
        )

    def gen_cte_window_outer_join(self) -> str:
        nl = self._nulls_last()
        win1 = self.rng.choice(
            (
                f"ROW_NUMBER() OVER (PARTITION BY a.grp ORDER BY a.id ASC{nl}, a.val ASC{nl}, a.tag ASC{nl})",
                f"SUM(a.val) OVER (PARTITION BY a.grp ORDER BY a.id ASC{nl}, a.val ASC{nl} ROWS BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW)",
                "SUM(a.val) OVER (PARTITION BY a.grp)",
                "COUNT(*) OVER ()",
                f"LAG(a.val, 1) OVER (PARTITION BY a.grp ORDER BY a.id ASC{nl}, a.val ASC{nl}, a.tag ASC{nl})",
            )
        )
        join1 = self.rng.choice(("LEFT JOIN", "RIGHT JOIN", "FULL OUTER JOIN"))
        join2 = self.rng.choice(("LEFT JOIN", "INNER JOIN", "RIGHT JOIN"))
        right_tbl = self.rng.choice(("b_tbl", "empty_t"))
        b_metric = "b.score" if right_tbl == "b_tbl" else "b.val"
        outer_pred = self.rng.choice(
            (
                f"({self._pred_3vl('j.w1')} OR {self._pred_3vl('j.b_val')})",
                f"({self._pred_3vl('j.val')} AND {self._pred_3vl('j.b_val')})",
                "COALESCE(j.b_val, j.w1, -1) >= 0",
                "NOT (j.b_val IS NULL AND j.w1 > 1)",
                "j.w1 = 1 OR j.c_w IS NULL",
            )
        )
        return (
            f"WITH cte_win AS ("
            f"SELECT a.id, a.grp, a.val, {win1} AS w1 "
            f"FROM a_tbl AS a WHERE {self._pred_3vl('a.val')} OR a.id IS NOT NULL"
            f"), "
            f"cte_join AS ("
            f"SELECT w.id, w.grp, w.val, w.w1, {b_metric} AS b_val, c.weight AS c_w "
            f"FROM cte_win AS w "
            f"{join1} {right_tbl} AS b ON w.id = b.id "
            f"{join2} c_tbl AS c ON b.id = c.ref_id"
            f") "
            f"SELECT j.id, j.grp, j.w1, j.b_val, j.c_w "
            f"FROM cte_join AS j "
            f"WHERE {outer_pred}"
        )

    def gen_3level_cte_window_pushdown(self) -> str:
        nl = self._nulls_last()
        cte1_pred = self._pred_3vl("b.score")
        outer_pred = self.rng.choice(
            (
                "f.w_sum IS NULL OR f.w_sum >= 0",
                "f.rn = 1 AND COALESCE(f.b_score, -1) <= 100",
                "NOT (f.b_score IS NULL) OR f.val < 0",
                f"{self._pred_3vl('f.b_score')} AND {self._pred_3vl('f.w_cnt')}",
            )
        )
        join_side = self.rng.choice(("LEFT JOIN", "FULL OUTER JOIN", "RIGHT JOIN"))
        return (
            f"WITH c1 AS ("
            f"SELECT b.id, b.grp, b.score, "
            f"CASE WHEN b.score IS NULL THEN NULL ELSE b.score + 1 END AS adj_score "
            f"FROM b_tbl AS b WHERE {cte1_pred} OR b.id = 1"
            f"), "
            f"c2 AS ("
            f"SELECT a.id, a.grp, a.val, c1.score AS b_score, c1.adj_score "
            f"FROM a_tbl AS a {join_side} c1 ON a.id = c1.id"
            f"), "
            f"c3 AS ("
            f"SELECT id, grp, val, b_score, "
            f"ROW_NUMBER() OVER (PARTITION BY grp ORDER BY id ASC{nl}, val ASC{nl}, b_score ASC{nl}) AS rn, "
            f"SUM(b_score) OVER (PARTITION BY grp) AS w_sum, "
            f"COUNT(*) OVER () AS w_cnt "
            f"FROM c2"
            f") "
            f"SELECT f.id, f.grp, f.rn, f.w_sum, f.w_cnt, f.b_score "
            f"FROM c3 AS f WHERE {outer_pred}"
        )

    def gen_cte_outer_join_exists_3vl(self) -> str:
        neg = "NOT " if self.rng.random() < 0.5 else ""
        join_side = self.rng.choice(("LEFT JOIN", "RIGHT JOIN", "FULL OUTER JOIN"))
        cte_filter = self.rng.choice(
            (
                "b.score IS NULL OR b.score > 0",
                "COALESCE(b.score, 0) >= 0",
                f"{neg}EXISTS (SELECT 1 FROM c_tbl AS s WHERE s.ref_id = b.id AND s.weight >= 0)",
                "b.id IN (SELECT c.ref_id FROM c_tbl AS c WHERE c.weight IS NOT NULL)",
            )
        )
        outer_exists = self.rng.choice(
            (
                f"{neg}EXISTS (SELECT 1 FROM c_tbl AS c WHERE c.ref_id = j.id)",
                f"j.b_score IS NULL OR {neg}EXISTS (SELECT 1 FROM c_tbl AS c WHERE c.ref_id = j.id)",
                "CASE WHEN j.b_score IS NULL THEN 0 ELSE j.b_score END >= 0",
            )
        )
        return (
            f"WITH filtered_b AS ("
            f"SELECT b.id, b.grp, b.score FROM b_tbl AS b WHERE {cte_filter}"
            f"), "
            f"joined AS ("
            f"SELECT a.id, a.val, fb.score AS b_score "
            f"FROM a_tbl AS a {join_side} filtered_b AS fb ON a.id = fb.id"
            f") "
            f"SELECT j.id, j.val, j.b_score FROM joined AS j WHERE {outer_exists}"
        )

    def gen_multi_ref_cte_window_join(self) -> str:
        nl = self._nulls_last()
        return (
            f"WITH base AS ("
            f"SELECT id, grp, val, "
            f"SUM(val) OVER (PARTITION BY grp) AS grp_sum, "
            f"LEAD(val, 1) OVER (PARTITION BY grp ORDER BY id ASC{nl}, val ASC{nl}, tag ASC{nl}) AS next_val "
            f"FROM a_tbl"
            f") "
            f"SELECT l.id, l.grp_sum, r.next_val "
            f"FROM base AS l "
            f"LEFT JOIN base AS r ON l.grp = r.grp AND r.val IS NOT NULL "
            f"WHERE {self._pred_3vl('l.grp_sum')} OR {self._pred_3vl('r.next_val')}"
        )

    def generate(self) -> str:
        gen_fn = self.rng.choice(
            (
                self.gen_cte_window_outer_join,
                self.gen_3level_cte_window_pushdown,
                self.gen_cte_outer_join_exists_3vl,
                self.gen_multi_ref_cte_window_join,
            )
        )
        return gen_fn()


# ============================================================================
# Track B: Postgres / MySQL / DuckDB / ClickHouse Cross-Dialect Edge Fuzzer
# ============================================================================


@dataclasses.dataclass
class TrackBFinding:
    src: str
    dst: str
    feature: str
    source_sql: str
    transpiled_sql: str
    reparsed_sql: str
    reason: str


def check_cross_transpile(sql: str, src: str, dst: str, feature: str) -> TrackBFinding | None:
    try:
        out_list = sqlglot.transpile(sql, read=src, write=dst)
        if not out_list:
            return TrackBFinding(src, dst, feature, sql, "", "", "empty_transpile_output")
        out_sql = out_list[0]
    except Exception as exc:
        return TrackBFinding(
            src, dst, feature, sql, "", "", f"transpile_crash: {type(exc).__name__}: {exc}"
        )

    try:
        ast_dst = sqlglot.parse_one(out_sql, read=dst, error_level=ErrorLevel.RAISE)
    except Exception as exc:
        return TrackBFinding(
            src,
            dst,
            feature,
            sql,
            out_sql,
            "",
            f"target_parse_error: {type(exc).__name__}: {exc}",
        )

    cmd = ast_dst.find(exp.Command)
    if cmd is not None:
        return TrackBFinding(
            src,
            dst,
            feature,
            sql,
            out_sql,
            "",
            f"target_command_fallback: {cmd.sql(dialect=dst)}",
        )

    try:
        reparsed_sql = ast_dst.sql(dialect=dst)
    except Exception as exc:
        return TrackBFinding(
            src,
            dst,
            feature,
            sql,
            out_sql,
            "",
            f"target_gen_error: {type(exc).__name__}: {exc}",
        )

    if reparsed_sql != out_sql:
        return TrackBFinding(src, dst, feature, sql, out_sql, reparsed_sql, "target_non_idempotent")

    return None


class TrackBGenerator:
    """Generates modern SQL idioms per source dialect for cross-transpilation fuzzing."""

    def __init__(self, src: str, rng: random.Random) -> None:
        self.src = src
        self.rng = rng

    def _q(self, ident: str) -> str:
        if self.src == "mysql":
            return f"`{ident}`"
        return f'"{ident}"'

    def gen_cte_and_setop(self) -> tuple[str, str]:
        union_op = "UNION DISTINCT" if self.src == "clickhouse" else "UNION"
        not_null = "NOT (score IS NULL)" if self.src == "clickhouse" else "score > -999"
        sql = (
            "WITH c1 AS (SELECT id, grp, COALESCE(val, 0) AS v FROM a_tbl WHERE id > 0), "
            "c2 AS (SELECT grp, SUM(v) AS sv FROM c1 GROUP BY grp) "
            f"SELECT c1.id, c2.sv FROM c1 LEFT JOIN c2 ON c1.grp = c2.grp "
            f"{union_op} SELECT id, score FROM b_tbl WHERE {not_null}"
        )
        return "cte_setop", sql

    def gen_window_and_filter(self) -> tuple[str, str]:
        if self.src in {"postgres", "duckdb"}:
            sql = (
                "SELECT id, grp, "
                "ROW_NUMBER() OVER (PARTITION BY grp ORDER BY id DESC NULLS LAST) AS rn, "
                "SUM(val) OVER (PARTITION BY grp ORDER BY id ROWS BETWEEN 1 PRECEDING AND CURRENT ROW) AS rs, "
                "COUNT(*) FILTER (WHERE val > 0) OVER (PARTITION BY grp) AS pos_cnt "
                "FROM a_tbl"
            )
        else:
            sql = (
                "SELECT id, grp, "
                "ROW_NUMBER() OVER (PARTITION BY grp ORDER BY id DESC) AS rn, "
                "SUM(val) OVER (PARTITION BY grp ORDER BY id ROWS BETWEEN 1 PRECEDING AND CURRENT ROW) AS rs, "
                "LAG(val, 1) OVER (PARTITION BY grp ORDER BY id) AS prev_v "
                "FROM a_tbl"
            )
        return "window_filter", sql

    def gen_qualify_or_distinct_on(self) -> tuple[str, str]:
        if self.src == "postgres":
            return (
                "distinct_on",
                "SELECT DISTINCT ON (grp) grp, id, val FROM a_tbl ORDER BY grp ASC, id DESC NULLS LAST",
            )
        if self.src == "duckdb":
            if self.rng.random() < 0.5:
                return (
                    "distinct_on",
                    "SELECT DISTINCT ON (grp) grp, id, val FROM a_tbl ORDER BY grp ASC, id DESC NULLS LAST",
                )
            return (
                "qualify",
                "SELECT id, grp, val FROM a_tbl QUALIFY ROW_NUMBER() OVER (PARTITION BY grp ORDER BY id) = 1",
            )
        if self.src == "clickhouse":
            return (
                "qualify",
                "SELECT id, grp, val FROM a_tbl QUALIFY ROW_NUMBER() OVER (PARTITION BY grp ORDER BY id) = 1",
            )
        return (
            "distinct_limit",
            "SELECT DISTINCT grp, id FROM a_tbl ORDER BY grp ASC, id DESC LIMIT 10 OFFSET 2",
        )

    def gen_json_ops(self) -> tuple[str, str]:
        if self.src == "postgres":
            return "json", "SELECT id, payload -> 'meta' ->> 'code' AS code FROM ev_tbl"
        if self.src == "duckdb":
            return "json", "SELECT id, payload ->> '$.meta.code' AS code FROM ev_tbl"
        if self.src == "mysql":
            return "json", "SELECT id, JSON_EXTRACT(payload, '$.meta.code') AS code FROM ev_tbl"
        return "json", "SELECT id, JSONExtractString(payload, 'meta', 'code') AS code FROM ev_tbl"

    def gen_casts_and_dates(self, include_varchar_len: bool = True) -> tuple[str, str]:
        if self.src == "postgres":
            vtype = "VARCHAR(20)" if include_varchar_len else "TEXT"
            return (
                "cast_date",
                f"SELECT CAST(val AS BIGINT) AS b, val::{vtype} AS s, "
                "DATE_TRUNC('day', created_at) AS d, EXTRACT(YEAR FROM created_at) AS y FROM a_tbl",
            )
        if self.src == "duckdb":
            return (
                "cast_date",
                "SELECT TRY_CAST(val AS BIGINT) AS b, CAST(val AS DECIMAL(10, 2)) AS dec_v, "
                "DATE_TRUNC('month', created_at) AS d FROM a_tbl",
            )
        if self.src == "mysql":
            return (
                "cast_date",
                "SELECT CAST(val AS SIGNED) AS b, CAST(val AS DECIMAL(10, 2)) AS dec_v, "
                "EXTRACT(YEAR FROM created_at) AS y FROM a_tbl",
            )
        return (
            "cast_date",
            "SELECT CAST(val AS Int64) AS b, toStartOfDay(created_at) AS d, "
            "EXTRACT(YEAR FROM created_at) AS y FROM a_tbl",
        )

    def gen_arrays_and_unnest(self) -> tuple[str, str]:
        if self.src == "postgres":
            return (
                "array_unnest",
                "SELECT id, ARRAY_AGG(val) AS vals, ARRAY_LENGTH(arr, 1) AS n FROM a_tbl GROUP BY id, arr",
            )
        if self.src == "duckdb":
            return (
                "array_unnest",
                "SELECT id, ARRAY_CONTAINS(arr, 1) AS has_one, ARRAY_AGG(val) AS vals "
                "FROM a_tbl GROUP BY id, arr",
            )
        if self.src == "clickhouse":
            return (
                "array_unnest",
                "SELECT id, has(arr, 1) AS has_one, groupArray(val) AS vals FROM a_tbl GROUP BY id, arr",
            )
        return (
            "array_unnest",
            "SELECT id, GROUP_CONCAT(val ORDER BY id DESC SEPARATOR ',') AS vals FROM a_tbl GROUP BY id",
        )

    def gen_case_quotes_limit(self) -> tuple[str, str]:
        q1 = self._q("order total")
        q2 = self._q("select")
        nulls = " NULLS LAST" if self.src != "mysql" else ""
        return (
            "case_quotes_limit",
            f"SELECT id, CASE WHEN val IS NULL THEN 'missing' WHEN val > 0 THEN 'it''s pos' ELSE 'neg' END AS {q1}, "
            f"COALESCE(NULLIF(val, 0), -1) AS {q2} "
            f"FROM a_tbl ORDER BY id DESC{nulls} LIMIT 5 OFFSET 2",
        )

    def gen_rollup_and_grouping_sets(self) -> tuple[str, str]:
        if self.src == "mysql":
            return (
                "rollup",
                "SELECT grp, tag, SUM(val) AS s FROM a_tbl GROUP BY grp, tag WITH ROLLUP",
            )
        if self.src == "clickhouse":
            return (
                "rollup",
                "SELECT grp, tag, SUM(val) AS s FROM a_tbl GROUP BY grp, tag WITH ROLLUP",
            )
        return (
            "grouping_sets",
            "SELECT grp, tag, SUM(val) AS s FROM a_tbl GROUP BY GROUPING SETS ((grp, tag), (grp), ())",
        )

    def gen_lateral_and_special_joins(self) -> tuple[str, str]:
        if self.src in {"postgres", "duckdb"}:
            if self.src == "duckdb" and self.rng.random() < 0.5:
                return (
                    "semi_anti_asof",
                    self.rng.choice(
                        (
                            "SELECT a.id FROM a_tbl AS a SEMI JOIN b_tbl AS b ON a.id = b.id",
                            "SELECT a.id FROM a_tbl AS a ANTI JOIN b_tbl AS b ON a.id = b.id",
                            "SELECT a.id, b.score FROM a_tbl AS a ASOF JOIN b_tbl AS b ON a.grp = b.grp AND a.val >= b.score",
                        )
                    ),
                )
            return (
                "lateral",
                "SELECT a.id, lat.mx FROM a_tbl AS a "
                "LEFT JOIN LATERAL (SELECT MAX(b.score) AS mx FROM b_tbl AS b WHERE b.grp = a.grp) AS lat ON TRUE",
            )
        if self.src == "clickhouse":
            return (
                "semi_anti_asof",
                self.rng.choice(
                    (
                        "SELECT a.id FROM a_tbl AS a LEFT SEMI JOIN b_tbl AS b ON a.id = b.id",
                        "SELECT a.id FROM a_tbl AS a LEFT ANTI JOIN b_tbl AS b ON a.id = b.id",
                        "SELECT a.id, b.score FROM a_tbl AS a ASOF JOIN b_tbl AS b ON a.grp = b.grp AND a.val >= b.score",
                    )
                ),
            )
        return (
            "lateral",
            "SELECT a.id, lat.mx FROM a_tbl AS a "
            "LEFT JOIN LATERAL (SELECT MAX(b.score) AS mx FROM b_tbl AS b WHERE b.grp = a.grp) AS lat ON TRUE",
        )

    def all_samples(self) -> list[tuple[str, str]]:
        samples = [
            self.gen_cte_and_setop(),
            self.gen_window_and_filter(),
            self.gen_qualify_or_distinct_on(),
            self.gen_json_ops(),
            self.gen_casts_and_dates(include_varchar_len=True),
            self.gen_arrays_and_unnest(),
            self.gen_case_quotes_limit(),
            self.gen_rollup_and_grouping_sets(),
            self.gen_lateral_and_special_joins(),
        ]
        if self.src == "postgres":
            samples.append(("is_not_null", "SELECT id FROM b_tbl WHERE score IS NOT NULL"))
        return samples


# Curated Track A cases (verified fast & 100% passing across engines)
CURATED_TRACK_A_PORTABLE: tuple[str, ...] = (
    (
        "WITH w AS ("
        "SELECT id, grp, val, "
        "SUM(val) OVER (PARTITION BY grp) AS grp_sum, "
        "COUNT(*) OVER () AS total_cnt "
        "FROM a_tbl"
        ") "
        "SELECT w.id, w.grp_sum, b.score "
        "FROM w LEFT JOIN b_tbl AS b ON w.id = b.id "
        "WHERE (b.score IS NULL OR w.grp_sum >= 0) AND NOT (w.val = 10 AND w.val = 20)"
    ),
    (
        "WITH c1 AS (SELECT id, grp, COALESCE(score, 0) AS s FROM b_tbl WHERE score IS NULL OR score >= 0), "
        "c2 AS (SELECT a.id, a.grp, a.val, c1.s FROM a_tbl AS a LEFT JOIN c1 ON a.id = c1.id) "
        "SELECT c2.id, c2.val, c2.s, c.weight "
        "FROM c2 LEFT JOIN c_tbl AS c ON c2.id = c.ref_id "
        "WHERE c2.s IS NULL OR c.weight IS NOT NULL"
    ),
    (
        "WITH base AS (SELECT id, grp, val FROM a_tbl WHERE val IN (10, 0, NULL) OR tag IS NULL), "
        "agg AS (SELECT grp, SUM(val) AS sv FROM base GROUP BY grp) "
        "SELECT b.id, b.val, agg.sv FROM base AS b LEFT JOIN agg ON b.grp = agg.grp "
        "WHERE CASE WHEN agg.sv IS NULL THEN 1 ELSE 0 END = 1 OR b.val >= 0"
    ),
)

CURATED_TRACK_A_DUCKDB: tuple[str, ...] = (
    (
        "WITH c1 AS ("
        "SELECT id, grp, val, "
        "ROW_NUMBER() OVER (PARTITION BY grp ORDER BY id ASC NULLS LAST, val ASC NULLS LAST, tag ASC NULLS LAST) AS rn, "
        "SUM(val) OVER (PARTITION BY grp) AS grp_sum "
        "FROM a_tbl"
        "), "
        "c2 AS ("
        "SELECT c1.id, c1.grp, c1.rn, c1.grp_sum, b.score "
        "FROM c1 FULL OUTER JOIN b_tbl AS b ON c1.id = b.id"
        ") "
        "SELECT id, grp, rn, grp_sum, score FROM c2 "
        "WHERE rn = 1 OR score IS NULL"
    ),
    (
        "WITH c1 AS (SELECT id, grp, score FROM b_tbl WHERE score IS NULL OR score > -5), "
        "c2 AS (SELECT a.id, a.val, c1.score FROM a_tbl AS a RIGHT JOIN c1 ON a.id = c1.id), "
        "c3 AS (SELECT id, val, score, COUNT(*) OVER () AS cnt FROM c2) "
        "SELECT id, val, score, cnt FROM c3 WHERE val IS NULL OR COALESCE(score, 0) >= 0"
    ),
)

CURATED_TRACK_A_EXECUTOR: tuple[str, ...] = (
    (
        "WITH c1 AS (SELECT id, grp, COALESCE(score, 0) AS s FROM b_tbl WHERE score IS NULL OR score >= 0), "
        "c2 AS (SELECT a.id, a.grp, a.val, c1.s FROM a_tbl AS a LEFT JOIN c1 ON a.id = c1.id) "
        "SELECT c2.id, c2.val, c2.s FROM c2 WHERE c2.s IS NULL OR c2.val >= 0"
    ),
    (
        "WITH base AS (SELECT id, grp, val FROM a_tbl WHERE val IS NULL OR val >= 0) "
        "SELECT b.id, b.val, c.weight FROM base AS b LEFT JOIN c_tbl AS c ON b.id = c.ref_id "
        "WHERE c.weight IS NULL OR b.val > 0"
    ),
)

# Curated Track B live-executable cross-dialect equivalence pairs (transpiled to DuckDB)
CURATED_TRACK_B_EXEC_TO_DUCKDB: tuple[tuple[str, str, str], ...] = (
    (
        "postgres",
        "SELECT DISTINCT ON (grp) grp, id, val FROM a_tbl ORDER BY grp ASC, id ASC NULLS LAST, val ASC NULLS LAST, tag ASC NULLS LAST",
        "SELECT DISTINCT ON (grp) grp, id, val FROM a_tbl ORDER BY grp ASC, id ASC NULLS LAST, val ASC NULLS LAST, tag ASC NULLS LAST",
    ),
    (
        "postgres",
        "SELECT grp, COUNT(*) FILTER (WHERE val > 0) AS pos_cnt, SUM(val) AS s FROM a_tbl GROUP BY grp",
        "SELECT grp, COUNT(*) FILTER (WHERE val > 0) AS pos_cnt, SUM(val) AS s FROM a_tbl GROUP BY grp",
    ),
    (
        "mysql",
        "SELECT `id`, CASE WHEN `val` IS NULL THEN -1 ELSE `val` END AS `v` FROM `a_tbl` WHERE `grp` = 1 ORDER BY `id` ASC, `v` ASC LIMIT 3 OFFSET 1",
        "SELECT id, CASE WHEN val IS NULL THEN -1 ELSE val END AS v FROM a_tbl WHERE grp = 1 ORDER BY id ASC, v ASC LIMIT 3 OFFSET 1",
    ),
    (
        "clickhouse",
        "SELECT id, CAST(COALESCE(val, 0) AS Int64) AS v FROM a_tbl WHERE grp = 1 UNION DISTINCT SELECT id, CAST(COALESCE(score, 0) AS Int64) AS v FROM b_tbl WHERE grp = 1",
        "SELECT id, CAST(COALESCE(val, 0) AS BIGINT) AS v FROM a_tbl WHERE grp = 1 UNION SELECT id, CAST(COALESCE(score, 0) AS BIGINT) AS v FROM b_tbl WHERE grp = 1",
    ),
    (
        "mysql",
        "SELECT grp, GROUP_CONCAT(tag ORDER BY id DESC SEPARATOR '|') AS tags FROM a_tbl WHERE tag IS NOT NULL GROUP BY grp",
        "SELECT grp, STRING_AGG(tag, '|' ORDER BY id DESC) AS tags FROM a_tbl WHERE tag IS NOT NULL GROUP BY grp",
    ),
)


class TestHour2FocusFuzzer(unittest.TestCase):
    engines: _EngineBundle

    @classmethod
    def setUpClass(cls) -> None:
        cls.engines = _EngineBundle()

    @classmethod
    def tearDownClass(cls) -> None:
        cls.engines.close()

    def test_track_a_nested_cte_window_outer_join_3vl(self) -> None:
        for sql in CURATED_TRACK_A_PORTABLE:
            with self.subTest(engine="sqlite", sql=sql):
                finding = check_track_a_query(
                    sql, "sqlite", "sqlite", self.engines.run_sqlite, allow_orig_error=False
                )
                self.assertIsNone(finding, msg=f"SQLite Track A divergence: {finding}")
            if self.engines.duck_conn is not None:
                with self.subTest(engine="duckdb", sql=sql):
                    finding = check_track_a_query(
                        sql, "duckdb", "duckdb", self.engines.run_duckdb, allow_orig_error=False
                    )
                    self.assertIsNone(finding, msg=f"DuckDB Track A divergence: {finding}")

        if self.engines.duck_conn is not None:
            for sql in CURATED_TRACK_A_DUCKDB:
                with self.subTest(engine="duckdb_adv", sql=sql):
                    finding = check_track_a_query(
                        sql, "duckdb", "duckdb", self.engines.run_duckdb, allow_orig_error=False
                    )
                    self.assertIsNone(finding, msg=f"DuckDB Track A adv divergence: {finding}")

        for sql in CURATED_TRACK_A_EXECUTOR:
            with self.subTest(engine="executor", sql=sql):
                sqlite_rows = self.engines.run_sqlite(sql)
                exec_orig = self.engines.run_executor(sql)
                opt_sql = optimize(sql, schema=TRACK_A_SCHEMA, dialect="sqlite").sql(
                    dialect="sqlite"
                )
                exec_opt = self.engines.run_executor(opt_sql)
                self.assertTrue(
                    _results_equal(sqlite_rows, exec_orig, coerce_bool=True),
                    msg=f"Executor vs SQLite mismatch:\nSQL: {sql}\nSQLite: {sqlite_rows}\nExec: {exec_orig}",
                )
                self.assertTrue(
                    _results_equal(exec_orig, exec_opt, coerce_bool=True),
                    msg=f"Executor orig vs opt mismatch:\nSQL: {sql}\nOpt: {opt_sql}",
                )

    def test_track_b_cross_dialect_all_12_pairs(self) -> None:
        rng = random.Random(2026)
        # Curated stable cross-transpile features verified across all 12 directed pairs
        # (unfixed cross-dialect edge bugs BUG-8/9/10/11 are exercised in CLI hunt mode).
        for src, dst in DIRECTED_PAIRS:
            gen = TrackBGenerator(src, rng)
            samples = [
                gen.gen_cte_and_setop(),
                gen.gen_window_and_filter(),
                gen.gen_json_ops(),
                gen.gen_casts_and_dates(include_varchar_len=False),
                gen.gen_case_quotes_limit(),
                gen.gen_rollup_and_grouping_sets(),
            ]
            for feature, sql in samples:
                if feature == "grouping_sets" and dst in {"mysql", "clickhouse"}:
                    continue
                with self.subTest(src=src, dst=dst, feature=feature):
                    finding = check_cross_transpile(sql, src, dst, feature)
                    self.assertIsNone(finding, msg=f"Cross-transpile failure: {finding}")

    def test_track_b_live_duckdb_execution_equivalence(self) -> None:
        if self.engines.duck_conn is None:
            self.skipTest("duckdb is not installed")
        for src, src_sql, reference_duckdb_sql in CURATED_TRACK_B_EXEC_TO_DUCKDB:
            with self.subTest(src=src, sql=src_sql):
                transpiled = sqlglot.transpile(src_sql, read=src, write="duckdb")[0]
                ref_rows = self.engines.run_duckdb(reference_duckdb_sql)
                got_rows = self.engines.run_duckdb(transpiled)
                ordered = (
                    sqlglot.parse_one(reference_duckdb_sql, read="duckdb").args.get("order")
                    is not None
                )
                self.assertTrue(
                    _results_equal(ref_rows, got_rows, ordered=ordered),
                    msg=(
                        f"Cross-dialect live DuckDB mismatch ({src} -> duckdb)!\n"
                        f"SRC SQL   : {src_sql}\n"
                        f"TRANSPILED: {transpiled}\n"
                        f"REF RES   : {ref_rows}\n"
                        f"GOT RES   : {got_rows}"
                    ),
                )


def run_hour2_hunt(
    queries: int = 100,
    seed: int = 101,
    track: str = "both",
    minimize: bool = True,
) -> tuple[list[TrackAFinding], list[TrackBFinding]]:
    rng = random.Random(seed)
    a_findings: list[TrackAFinding] = []
    b_findings: list[TrackBFinding] = []
    seen_a: set[tuple[str, str, str | None, str]] = set()
    seen_b: set[tuple[str, str, str, str, str]] = set()

    if track in {"a", "both"}:
        engines = _EngineBundle()
        try:
            gen_duck = TrackAGenerator(rng, dialect="duckdb")
            gen_sqlite = TrackAGenerator(rng, dialect="sqlite")
            for _ in range(queries):
                if engines.duck_conn is not None:
                    dsql = gen_duck.generate()
                    f = check_track_a_query(dsql, "duckdb", "duckdb", engines.run_duckdb)
                    if f is not None:
                        if minimize:
                            target_r = f.reason.split(":", 1)[0]
                            min_sql = minimize_sql(
                                dsql,
                                lambda c, tr=target_r: (
                                    (
                                        r := check_track_a_query(
                                            c, "duckdb", "duckdb", engines.run_duckdb, bisect=False
                                        )
                                    )
                                    is not None
                                    and r.reason.split(":", 1)[0] == tr
                                ),
                                read="duckdb",
                                write="duckdb",
                                max_steps=120,
                            ).minimized_sql
                            f = (
                                check_track_a_query(min_sql, "duckdb", "duckdb", engines.run_duckdb)
                                or f
                            )
                        key_a = (f.engine, f.reason.split(":", 1)[0], f.culprit_rule, f.sql)
                        if key_a not in seen_a:
                            seen_a.add(key_a)
                            a_findings.append(f)

                ssql = gen_sqlite.generate()
                f = check_track_a_query(ssql, "sqlite", "sqlite", engines.run_sqlite)
                if f is not None:
                    if minimize:
                        target_r = f.reason.split(":", 1)[0]
                        min_sql = minimize_sql(
                            ssql,
                            lambda c, tr=target_r: (
                                (
                                    r := check_track_a_query(
                                        c, "sqlite", "sqlite", engines.run_sqlite, bisect=False
                                    )
                                )
                                is not None
                                and r.reason.split(":", 1)[0] == tr
                            ),
                            read="sqlite",
                            write="sqlite",
                            max_steps=120,
                        ).minimized_sql
                        f = (
                            check_track_a_query(min_sql, "sqlite", "sqlite", engines.run_sqlite)
                            or f
                        )
                    key_a = (f.engine, f.reason.split(":", 1)[0], f.culprit_rule, f.sql)
                    if key_a not in seen_a:
                        seen_a.add(key_a)
                        a_findings.append(f)
        finally:
            engines.close()

    if track in {"b", "both"}:
        per_pair = max(1, queries // len(DIRECTED_PAIRS))
        for src, dst in DIRECTED_PAIRS:
            gen_b = TrackBGenerator(src, rng)
            for _ in range(per_pair):
                for feature, sql in gen_b.all_samples():
                    fb = check_cross_transpile(sql, src, dst, feature)
                    if fb is not None:
                        if minimize:
                            target_r = fb.reason.split(":", 1)[0]
                            min_sql = minimize_sql(
                                sql,
                                lambda c, s=src, d=dst, feat=feature, tr=target_r: (
                                    (r := check_cross_transpile(c, s, d, feat)) is not None
                                    and r.reason.split(":", 1)[0] == tr
                                ),
                                read=src,
                                write=src,
                                max_steps=120,
                            ).minimized_sql
                            fb = check_cross_transpile(min_sql, src, dst, feature) or fb
                        key_b = (
                            fb.src,
                            fb.dst,
                            fb.feature,
                            fb.reason.split(":", 1)[0],
                            fb.source_sql,
                        )
                        if key_b not in seen_b:
                            seen_b.add(key_b)
                            b_findings.append(fb)

    return a_findings, b_findings


def _parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Hour 2 focused SQLGlot differential & cross-dialect fuzzer"
    )
    parser.add_argument("--queries", type=int, default=100, help="Queries per engine / hunt budget")
    parser.add_argument("--seed", type=int, default=101, help="PRNG seed")
    parser.add_argument(
        "--track",
        choices=("a", "b", "both"),
        default="both",
        help="Track A (CTE/window/outer-join/3VL), Track B (PG/MySQL/DuckDB/CH cross-transpile), or both",
    )
    parser.add_argument("--no-minimize", action="store_true", help="Disable ddmin query shrinking")
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = _parse_args(argv)
    t0 = time.perf_counter()
    a_findings, b_findings = run_hour2_hunt(
        queries=args.queries, seed=args.seed, track=args.track, minimize=not args.no_minimize
    )
    elapsed = time.perf_counter() - t0
    print(
        f"Hour 2 focus hunt complete in {elapsed:.2f}s (queries={args.queries}, seed={args.seed}, track={args.track})"
    )
    print(f"Track A unique findings: {len(a_findings)}")
    for idx, fa in enumerate(a_findings, start=1):
        print(
            f"\n--- Track A #{idx} [{fa.engine}/{fa.dialect}] ({fa.reason}) culprit={fa.culprit_rule} ---"
        )
        print(f"  ORIG: {fa.sql}")
        if fa.optimized_sql:
            print(f"  OPT : {fa.optimized_sql}")
        if fa.orig_rows is not None:
            print(f"  ORIG RES ({len(fa.orig_rows)}): {fa.orig_rows[:6]}")
        if fa.opt_rows is not None:
            print(f"  OPT  RES ({len(fa.opt_rows)}): {fa.opt_rows[:6]}")

    print(f"\nTrack B unique findings: {len(b_findings)}")
    for idx, fb in enumerate(b_findings, start=1):
        print(f"\n--- Track B #{idx} [{fb.src} -> {fb.dst}] ({fb.feature}: {fb.reason}) ---")
        print(f"  SRC : {fb.source_sql}")
        if fb.transpiled_sql:
            print(f"  OUT : {fb.transpiled_sql}")
        if fb.reparsed_sql and fb.reparsed_sql != fb.transpiled_sql:
            print(f"  OUT2: {fb.reparsed_sql}")

    return 1 if (a_findings or b_findings) else 0


if __name__ == "__main__":
    sys.exit(main())
