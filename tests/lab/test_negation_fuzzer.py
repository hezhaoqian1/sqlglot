from __future__ import annotations

import argparse
import importlib.util
import math
import random
import sqlite3
import sys
import unittest
from dataclasses import dataclass

import sqlglot
from sqlglot.errors import ErrorLevel
from sqlglot.optimizer import optimize
from tests.lab.ddmin import ddmin_list

_HAS_DUCKDB = importlib.util.find_spec("duckdb") is not None

DUCKDB_SETUP_SQL = """
CREATE TABLE t1 (
    id INT, grp INT, val INT, score DOUBLE, d DATE, ts TIMESTAMP,
    flag BOOLEAN, tag VARCHAR
);
INSERT INTO t1 VALUES
  (1, 1, 10, 1.5, DATE '2024-01-01', TIMESTAMP '2024-01-01 00:00:00', TRUE, 'abc'),
  (2, 1, 20, 0.0, DATE '2024-01-01', TIMESTAMP '2024-01-01 12:30:00', FALSE, 'def'),
  (3, 2, NULL, NULL, DATE '2024-01-31', TIMESTAMP '2024-01-31 23:59:59', NULL, 'a_c'),
  (4, 2, 10, -5.0, DATE '2024-02-29', TIMESTAMP '2024-02-29 06:00:00', TRUE, NULL),
  (5, 3, 30, 10.0, NULL, NULL, FALSE, ''),
  (6, NULL, 0, 2.5, DATE '2023-12-31', TIMESTAMP '2023-12-31 23:59:59', NULL, 'ABC');

CREATE TABLE t2 (id INT, ref_id INT, grp INT, val INT, flag BOOLEAN, tag VARCHAR);
INSERT INTO t2 VALUES
  (1, 1, 1, 10, TRUE, 'abc'),
  (2, 1, 2, 20, FALSE, 'def'),
  (3, 2, 1, NULL, NULL, NULL),
  (4, 3, 2, 10, TRUE, 'a_c'),
  (5, 9, 3, 30, FALSE, 'zzz'),
  (6, NULL, NULL, NULL, NULL, NULL);

CREATE TABLE empty_t (id INT, ref_id INT, val INT);
"""

SQLITE_SETUP_SQL = """
CREATE TABLE t1 (id INT, grp INT, val INT, score REAL, flag INT, tag TEXT);
INSERT INTO t1 VALUES
  (1, 1, 10, 1.5, 1, 'abc'),
  (2, 1, 20, 0.0, 0, '5'),
  (3, 2, NULL, NULL, NULL, '0'),
  (4, 2, 10, -5.0, 1, '05'),
  (5, 3, 30, 10.0, 0, '5abc'),
  (6, NULL, 0, 2.5, NULL, '');

CREATE TABLE t2 (id INT, ref_id INT, grp INT, val INT, flag INT, tag TEXT);
INSERT INTO t2 VALUES
  (1, 1, 1, 10, 1, 'abc'),
  (2, 1, 2, 20, 0, '5'),
  (3, 2, 1, NULL, NULL, NULL),
  (4, 3, 2, 10, 1, '0'),
  (5, 9, 3, 30, 0, 'zzz'),
  (6, NULL, NULL, NULL, NULL, NULL);

CREATE TABLE empty_t (id INT, ref_id INT, val INT);
"""

DUCKDB_SCHEMA: dict[str, object] = {
    "t1": {
        "id": "INT",
        "grp": "INT",
        "val": "INT",
        "score": "DOUBLE",
        "d": "DATE",
        "ts": "TIMESTAMP",
        "flag": "BOOLEAN",
        "tag": "VARCHAR",
    },
    "t2": {
        "id": "INT",
        "ref_id": "INT",
        "grp": "INT",
        "val": "INT",
        "flag": "BOOLEAN",
        "tag": "VARCHAR",
    },
    "empty_t": {"id": "INT", "ref_id": "INT", "val": "INT"},
}

SQLITE_SCHEMA: dict[str, object] = {
    "t1": {
        "id": "INT",
        "grp": "INT",
        "val": "INT",
        "score": "REAL",
        "flag": "INT",
        "tag": "TEXT",
    },
    "t2": {
        "id": "INT",
        "ref_id": "INT",
        "grp": "INT",
        "val": "INT",
        "flag": "INT",
        "tag": "TEXT",
    },
    "empty_t": {"id": "INT", "ref_id": "INT", "val": "INT"},
}

RowKey = tuple[tuple[int, str, str], ...]


@dataclass(frozen=True)
class NegationFailure:
    engine: str
    opt_dialect: str
    orig_sql: str
    minimized_sql: str
    opt_sql: str
    orig_rows: list[RowKey]
    opt_rows: list[RowKey] | str


def _norm_val(val: object) -> tuple[int, str, str]:
    if val is None:
        return (0, "", "")
    if isinstance(val, bool):
        return (1, "bool", "1" if val else "0")
    if isinstance(val, float) and math.isnan(val):
        return (1, "float", "NaN")
    return (1, type(val).__name__, str(val))


def _norm_rows(rows: list[tuple[object, ...]]) -> list[RowKey]:
    return sorted(tuple(_norm_val(v) for v in row) for row in rows)


def _gen_duck_atom(rng: random.Random, has_b: bool) -> str:
    cols = (
        ["a.val", "a.grp", "a.score", "b.val", "b.grp"] if has_b else ["a.val", "a.grp", "a.score"]
    )
    col = rng.choice(cols)
    val = rng.choice(["0", "10", "20", "NULL", "a.grp", "b.val" if has_b else "a.val"])
    # Note: ALL(arr)/SOME(arr) array quantifiers are excluded until B-1 lands.
    kind = rng.choice(
        [
            "eq",
            "neq",
            "cmp",
            "arith_cmp",
            "is_null",
            "is_not_null",
            "is_distinct",
            "is_not_distinct",
            "between",
            "not_between",
            "between_sym",
            "in_list",
            "not_in_list",
            "like",
            "not_like",
            "ilike",
            "flag_is",
            "date_cmp",
            "ts_date_cmp",
            "date_trunc_cmp",
            "case_bool",
            "coalesce_cmp",
            "self_cmp",
            "subq_exists",
            "subq_in",
        ]
    )
    if kind == "eq":
        return f"{col} = {val}"
    if kind == "neq":
        return f"{col} <> {val}"
    if kind == "cmp":
        op = rng.choice(["<", "<=", ">", ">="])
        return f"{col} {op} {rng.choice(['0', '10', '20', 'a.grp'])}"
    if kind == "arith_cmp":
        op = rng.choice(["=", "<>", "<", "<=", ">", ">="])
        if rng.random() < 0.5:
            return f"a.val + {rng.choice(['1', '5'])} {op} {rng.choice(['10', '11', '20'])}"
        return f"{rng.choice(['5', '25'])} - a.val {op} {rng.choice(['2', '5', '15'])}"
    if kind == "is_null":
        return f"{col} IS NULL"
    if kind == "is_not_null":
        return f"{col} IS NOT NULL"
    if kind == "is_distinct":
        return f"{col} IS DISTINCT FROM {val}"
    if kind == "is_not_distinct":
        return f"{col} IS NOT DISTINCT FROM {val}"
    if kind == "between":
        lo = rng.choice(["0", "10", "20", "NULL"])
        hi = rng.choice(["10", "20", "30", "NULL"])
        return f"a.val BETWEEN {lo} AND {hi}"
    if kind == "not_between":
        lo = rng.choice(["0", "10", "20", "NULL"])
        hi = rng.choice(["10", "20", "30", "NULL"])
        return f"a.val NOT BETWEEN {lo} AND {hi}"
    if kind == "between_sym":
        neg = rng.choice(["", "NOT "])
        lo = rng.choice(["20", "10", "NULL"])
        hi = rng.choice(["10", "20", "NULL"])
        return f"a.val {neg}BETWEEN SYMMETRIC {lo} AND {hi}"
    if kind == "in_list":
        return f"{col} IN ({rng.choice(['10, 20', '10, NULL', '0, 10, 20', 'a.grp, 10'])})"
    if kind == "not_in_list":
        return f"{col} NOT IN ({rng.choice(['10, 20', '10, NULL', '0, 10'])})"
    if kind == "like":
        return (
            f"a.tag LIKE {rng.choice([chr(39) + 'a%' + chr(39), chr(39) + '%c' + chr(39), 'NULL'])}"
        )
    if kind == "not_like":
        return f"a.tag NOT LIKE {rng.choice([chr(39) + 'a%' + chr(39), chr(39) + '%c' + chr(39)])}"
    if kind == "ilike":
        neg = rng.choice(["", "NOT "])
        return f"a.tag {neg}ILIKE 'a%'"
    if kind == "flag_is":
        fcol = rng.choice(["a.flag", "b.flag"] if has_b else ["a.flag"])
        is_op = rng.choice(
            ["IS TRUE", "IS FALSE", "IS NOT TRUE", "IS NOT FALSE", "IS UNKNOWN", "IS NOT UNKNOWN"]
        )
        return f"{fcol} {is_op}"
    if kind == "date_cmp":
        op = rng.choice(["=", "<>", "<", "<=", ">", ">="])
        return f"a.d + INTERVAL '1' DAY {op} DATE '2024-01-02'"
    if kind == "ts_date_cmp":
        op = rng.choice(["=", "<>", "<", "<=", ">", ">="])
        return f"CAST(a.ts AS DATE) {op} DATE '2024-01-01'"
    if kind == "date_trunc_cmp":
        op = rng.choice(["=", "<>", "<", "<=", ">", ">="])
        return f"DATE_TRUNC('month', a.ts) {op} TIMESTAMP '2024-01-01 00:00:00'"
    if kind == "case_bool":
        return rng.choice(
            [
                "CASE WHEN NOT (a.val = 10) THEN TRUE WHEN a.val = 20 THEN FALSE END",
                "CASE WHEN a.flag IS NOT TRUE THEN a.val = 10 ELSE a.val = 20 END",
                "CASE WHEN a.val IS NULL THEN FALSE ELSE NOT (a.val < 5) END",
            ]
        )
    if kind == "coalesce_cmp":
        return f"COALESCE({col}, {rng.choice(['0', '10'])}) = {rng.choice(['0', '10'])}"
    if kind == "self_cmp":
        return f"{col} {rng.choice(['=', '<>', '<', '<='])} {col}"
    if kind == "subq_exists":
        neg = rng.choice(["EXISTS", "NOT EXISTS"])
        inner = rng.choice(["c.val = 10", "c.val > a.val", "c.val IS NULL", "TRUE"])
        return f"{neg} (SELECT 1 FROM t2 AS c WHERE c.ref_id = a.id AND {inner})"
    neg = rng.choice(["IN", "NOT IN"])
    tbl = rng.choice(["t2", "empty_t"])
    corr = " WHERE c.ref_id = a.id" if rng.random() < 0.5 else ""
    return f"a.val {neg} (SELECT c.val FROM {tbl} AS c{corr})"


def _wrap_duck_neg(rng: random.Random, expr: str) -> str:
    return rng.choice(
        [
            f"NOT ({expr})",
            f"NOT (NOT ({expr}))",
            f"({expr}) IS NOT TRUE",
            f"({expr}) IS NOT FALSE",
            f"({expr}) IS FALSE",
        ]
    )


def _gen_duck_clauses(rng: random.Random, has_b: bool) -> list[str]:
    num_clauses = rng.randint(1, 3)
    clauses: list[str] = []
    for _ in range(num_clauses):
        if rng.random() < 0.55:
            left = _gen_duck_atom(rng, has_b)
            right = _gen_duck_atom(rng, has_b)
            if rng.random() < 0.5:
                left = _wrap_duck_neg(rng, left)
            if rng.random() < 0.5:
                right = _wrap_duck_neg(rng, right)
            combined = f"({left} {rng.choice(['AND', 'OR'])} {right})"
            clauses.append(_wrap_duck_neg(rng, combined) if rng.random() < 0.8 else combined)
        else:
            atom = _gen_duck_atom(rng, has_b)
            clauses.append(_wrap_duck_neg(rng, atom) if rng.random() < 0.8 else atom)
    return clauses


def _build_duck_query(mode: str, jtype: str, join_not: str, clauses: list[str]) -> str:
    pred = " AND ".join(clauses)
    if mode == "where_single":
        return f"SELECT a.id FROM t1 AS a WHERE {pred}"
    if mode == "select_3vl":
        return f"SELECT a.id, ({pred}) AS p FROM t1 AS a"
    if mode == "having_not":
        return (
            f"SELECT a.grp, COUNT(*) AS cnt FROM t1 AS a GROUP BY a.grp "
            f"HAVING NOT (COUNT(*) = 1 AND {join_not})"
        )
    if mode == "left_join_on_not":
        return (
            f"SELECT a.id, b.id AS bid FROM t1 AS a "
            f"LEFT JOIN t2 AS b ON a.id = b.ref_id AND NOT ({join_not}) "
            f"WHERE {pred}"
        )
    return f"SELECT a.id, b.id AS bid FROM t1 AS a {jtype} t2 AS b ON a.id = b.ref_id WHERE {pred}"


def _gen_sqlite_atom(rng: random.Random, has_b: bool) -> str:
    cols = ["a.val", "a.grp", "b.val"] if has_b else ["a.val", "a.grp"]
    col = rng.choice(cols)
    val = rng.choice(["0", "10", "20", "NULL", "a.grp"])
    # Note: SQLite correlated non-equi NOT EXISTS (B-7 ARRAY_AGG) is excluded until B-7 lands.
    # SQLite TEXT + 1 arithmetic IS actively fuzzed here (fixed by Commit #14 B-4!).
    kind = rng.choice(
        [
            "eq",
            "neq",
            "cmp",
            "arith_cmp",
            "text_arith_cmp",
            "is",
            "is_not",
            "is_null",
            "is_not_null",
            "between",
            "not_between",
            "in_list",
            "not_in_list",
            "like",
            "not_like",
            "case_bool",
            "self_cmp",
            "exists_equi",
            "in_uncorr",
        ]
    )
    if kind == "eq":
        return f"{col} = {val}"
    if kind == "neq":
        return f"{col} <> {val}"
    if kind == "cmp":
        return f"{col} {rng.choice(['<', '<=', '>', '>='])} {rng.choice(['0', '10', '20'])}"
    if kind == "arith_cmp":
        if rng.random() < 0.5:
            return f"a.val + {rng.choice(['1', '5'])} {rng.choice(['=', '<>', '<', '>'])} {rng.choice(['10', '11', '20'])}"
        return f"5 - a.val {rng.choice(['=', '<>', '<', '>'])} {rng.choice(['2', '5'])}"
    if kind == "text_arith_cmp":
        if rng.random() < 0.5:
            return f"a.tag + 1 {rng.choice(['=', '<>', '>', '<'])} {rng.choice(['1', '5', '6'])}"
        return f"5 - a.tag {rng.choice(['=', '<>'])} {rng.choice(['0', '5'])}"
    if kind == "is":
        return f"{col} IS {val}"
    if kind == "is_not":
        return f"{col} IS NOT {val}"
    if kind == "is_null":
        return f"{col} IS NULL"
    if kind == "is_not_null":
        return f"{col} IS NOT NULL"
    if kind == "between":
        lo = rng.choice(["0", "10", "20", "NULL"])
        hi = rng.choice(["10", "20", "NULL"])
        return f"a.val BETWEEN {lo} AND {hi}"
    if kind == "not_between":
        lo = rng.choice(["0", "10", "20", "NULL"])
        hi = rng.choice(["10", "20", "NULL"])
        return f"a.val NOT BETWEEN {lo} AND {hi}"
    if kind == "in_list":
        return f"{col} IN ({rng.choice(['10, 20', '10, NULL', '0, 10'])})"
    if kind == "not_in_list":
        return f"{col} NOT IN ({rng.choice(['10, 20', '10, NULL', '0, 10'])})"
    if kind == "like":
        return "a.tag LIKE 'a%'"
    if kind == "not_like":
        return "a.tag NOT LIKE 'a%'"
    if kind == "case_bool":
        return "CASE WHEN NOT (a.val = 10) THEN 1 WHEN a.val = 20 THEN 0 END"
    if kind == "self_cmp":
        return f"{col} {rng.choice(['=', '<>'])} {col}"
    if kind == "exists_equi":
        neg = rng.choice(["EXISTS", "NOT EXISTS"])
        inner = rng.choice(["c.val = 10", "c.val IS NULL", "1 = 1"])
        return f"{neg} (SELECT 1 FROM t2 AS c WHERE c.ref_id = a.id AND {inner})"
    neg = rng.choice(["IN", "NOT IN"])
    tbl = rng.choice(["t2", "empty_t"])
    return f"a.val {neg} (SELECT c.val FROM {tbl} AS c)"


def _gen_sqlite_clauses(rng: random.Random, has_b: bool) -> list[str]:
    num_clauses = rng.randint(1, 3)
    clauses: list[str] = []
    for _ in range(num_clauses):
        if rng.random() < 0.55:
            left = _gen_sqlite_atom(rng, has_b)
            right = _gen_sqlite_atom(rng, has_b)
            if rng.random() < 0.5:
                left = f"NOT ({left})"
            if rng.random() < 0.5:
                right = f"NOT ({right})"
            combined = f"({left} {rng.choice(['AND', 'OR'])} {right})"
            clauses.append(rng.choice([f"NOT {combined}", f"NOT (NOT {combined})", combined]))
        else:
            atom = _gen_sqlite_atom(rng, has_b)
            clauses.append(rng.choice([f"NOT ({atom})", f"NOT (NOT ({atom}))", atom]))
    return clauses


def _build_sqlite_query(mode: str, join_not: str, clauses: list[str]) -> str:
    pred = " AND ".join(clauses)
    if mode == "where_single":
        return f"SELECT a.id FROM t1 AS a WHERE {pred}"
    if mode == "select_3vl":
        return f"SELECT a.id, ({pred}) AS p FROM t1 AS a"
    if mode == "having_not":
        return (
            f"SELECT a.grp, COUNT(*) AS cnt FROM t1 AS a GROUP BY a.grp "
            f"HAVING NOT (COUNT(*) = 1 AND {join_not})"
        )
    return (
        f"SELECT a.id, b.id AS bid FROM t1 AS a "
        f"LEFT JOIN t2 AS b ON a.id = b.ref_id AND NOT ({join_not}) "
        f"WHERE {pred}"
    )


def run_negation_fuzz(
    iterations: int = 40,
    seed: int = 2026,
    engines: tuple[str, ...] = ("sqlite", "duckdb", "postgres_duckdb"),
    minimize: bool = True,
) -> list[NegationFailure]:
    """Run differential negation-preservation fuzzing against live SQLite and DuckDB."""
    rng = random.Random(seed)
    failures: list[NegationFailure] = []

    if "sqlite" in engines:
        con_sq = sqlite3.connect(":memory:")
        try:
            con_sq.executescript(SQLITE_SETUP_SQL)

            def check_sqlite(sql: str) -> tuple[bool, str, list[RowKey], list[RowKey] | str]:
                orig_rows = _norm_rows(con_sq.execute(sql).fetchall())
                try:
                    opt_sql = optimize(
                        sqlglot.parse_one(sql, read="sqlite", error_level=ErrorLevel.RAISE),
                        schema=SQLITE_SCHEMA,
                        dialect="sqlite",
                    ).sql("sqlite")
                except Exception as exc:
                    return False, "", orig_rows, f"OPT_ERR: {type(exc).__name__}: {exc}"
                try:
                    opt_rows = _norm_rows(con_sq.execute(opt_sql).fetchall())
                except Exception as exc:
                    return False, opt_sql, orig_rows, f"DB_ERR: {type(exc).__name__}: {exc}"
                return orig_rows == opt_rows, opt_sql, orig_rows, opt_rows

            for _ in range(iterations):
                mode = rng.choice(["where_single", "select_3vl", "left_join_on_not", "having_not"])
                has_b = mode == "left_join_on_not"
                join_not = rng.choice(["b.val = 10", "b.val IS NULL"]) if has_b else "a.grp = 1"
                clauses = _gen_sqlite_clauses(rng, has_b=has_b)
                sql = _build_sqlite_query(mode, join_not, clauses)
                try:
                    con_sq.execute(sql).fetchall()
                except Exception:
                    continue
                ok, opt_sql, orig_rows, opt_rows = check_sqlite(sql)
                if not ok:
                    min_sql = sql
                    if minimize and len(clauses) > 1 and mode != "having_not":
                        shrunk = ddmin_list(
                            clauses,
                            lambda sub: (
                                not check_sqlite(_build_sqlite_query(mode, join_not, sub))[0]
                            ),
                            min_size=1,
                        )
                        min_sql = _build_sqlite_query(mode, join_not, shrunk)
                        _, opt_sql, orig_rows, opt_rows = check_sqlite(min_sql)
                    failures.append(
                        NegationFailure(
                            engine="sqlite",
                            opt_dialect="sqlite",
                            orig_sql=sql,
                            minimized_sql=min_sql,
                            opt_sql=opt_sql,
                            orig_rows=orig_rows,
                            opt_rows=opt_rows,
                        )
                    )
        finally:
            con_sq.close()

    if _HAS_DUCKDB and ("duckdb" in engines or "postgres_duckdb" in engines):
        import duckdb

        con_duck = duckdb.connect(":memory:")
        try:
            for stmt in DUCKDB_SETUP_SQL.strip().split(";"):
                if stmt.strip():
                    con_duck.execute(stmt)

            def check_duck(
                sql: str, opt_dialect: str
            ) -> tuple[bool, str, list[RowKey], list[RowKey] | str]:
                orig_rows = _norm_rows(con_duck.execute(sql).fetchall())
                try:
                    opt_sql = optimize(
                        sqlglot.parse_one(sql, read=opt_dialect, error_level=ErrorLevel.RAISE),
                        schema=DUCKDB_SCHEMA,
                        dialect=opt_dialect,
                    ).sql("duckdb")
                except Exception as exc:
                    return False, "", orig_rows, f"OPT_ERR: {type(exc).__name__}: {exc}"
                try:
                    opt_rows = _norm_rows(con_duck.execute(opt_sql).fetchall())
                except Exception as exc:
                    return (
                        False,
                        opt_sql,
                        orig_rows,
                        f"DB_ERR: {type(exc).__name__}: {str(exc).splitlines()[0]}",
                    )
                return orig_rows == opt_rows, opt_sql, orig_rows, opt_rows

            duck_dialects: list[tuple[str, str]] = []
            if "duckdb" in engines:
                duck_dialects.append(("duckdb", "duckdb"))
            if "postgres_duckdb" in engines:
                duck_dialects.append(("postgres_duckdb", "postgres"))

            for engine_name, opt_dialect in duck_dialects:
                for _ in range(iterations):
                    mode = rng.choice(
                        [
                            "where_single",
                            "select_3vl",
                            "where_outer",
                            "left_join_on_not",
                            "having_not",
                        ]
                    )
                    has_b = mode in ("where_outer", "left_join_on_not")
                    jtype = rng.choice(["LEFT JOIN", "RIGHT JOIN", "FULL OUTER JOIN"])
                    join_not = rng.choice(["b.val = 10", "b.val IS NULL"]) if has_b else "a.grp = 1"
                    clauses = _gen_duck_clauses(rng, has_b=has_b)
                    sql = _build_duck_query(mode, jtype, join_not, clauses)
                    try:
                        con_duck.execute(sql).fetchall()
                    except Exception:
                        continue
                    ok, opt_sql, orig_rows, opt_rows = check_duck(sql, opt_dialect)
                    if not ok:
                        min_sql = sql
                        if minimize and len(clauses) > 1 and mode != "having_not":
                            shrunk = ddmin_list(
                                clauses,
                                lambda sub: (
                                    not check_duck(
                                        _build_duck_query(mode, jtype, join_not, sub),
                                        opt_dialect,
                                    )[0]
                                ),
                                min_size=1,
                            )
                            min_sql = _build_duck_query(mode, jtype, join_not, shrunk)
                            _, opt_sql, orig_rows, opt_rows = check_duck(min_sql, opt_dialect)
                        failures.append(
                            NegationFailure(
                                engine=engine_name,
                                opt_dialect=opt_dialect,
                                orig_sql=sql,
                                minimized_sql=min_sql,
                                opt_sql=opt_sql,
                                orig_rows=orig_rows,
                                opt_rows=opt_rows,
                            )
                        )
        finally:
            con_duck.close()

    return failures


class TestNegationPreservationFuzzer(unittest.TestCase):
    """Permanent differential negation-preservation optimizer fuzzer (SQLite, DuckDB, PG->DuckDB)."""

    def test_sqlite_negation_preservation_fuzz(self) -> None:
        failures = run_negation_fuzz(
            iterations=40,
            seed=2026,
            engines=("sqlite",),
            minimize=True,
        )
        self.assertEqual(
            failures,
            [],
            msg="\n".join(
                f"[{f.engine}/{f.opt_dialect}]\n  MIN : {f.minimized_sql}\n"
                f"  OPT : {f.opt_sql}\n  ORIG: {f.orig_rows}\n  ACT : {f.opt_rows}"
                for f in failures[:3]
            ),
        )

    def test_duckdb_and_postgres_negation_preservation_fuzz(self) -> None:
        if not _HAS_DUCKDB:
            return
        failures = run_negation_fuzz(
            iterations=35,
            seed=2026,
            engines=("duckdb", "postgres_duckdb"),
            minimize=True,
        )
        self.assertEqual(
            failures,
            [],
            msg="\n".join(
                f"[{f.engine}/{f.opt_dialect}]\n  MIN : {f.minimized_sql}\n"
                f"  OPT : {f.opt_sql}\n  ORIG: {f.orig_rows}\n  ACT : {f.opt_rows}"
                for f in failures[:3]
            ),
        )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Differential negation-preservation optimizer fuzzer with ddmin shrinking."
    )
    parser.add_argument("--iterations", type=int, default=150, help="Queries per engine.")
    parser.add_argument("--seed", type=int, default=42, help="PRNG seed.")
    parser.add_argument(
        "--engines",
        type=str,
        default="sqlite,duckdb,postgres_duckdb",
        help="Comma-separated engines: sqlite, duckdb, postgres_duckdb.",
    )
    parser.add_argument("--no-minimize", action="store_true", help="Disable ddmin shrinking.")
    args = parser.parse_args(argv)
    engines = tuple(e.strip() for e in args.engines.split(",") if e.strip())

    failures = run_negation_fuzz(
        iterations=args.iterations,
        seed=args.seed,
        engines=engines,
        minimize=not args.no_minimize,
    )
    print(
        f"Negation preservation sweep complete: engines={engines}, "
        f"iterations/engine={args.iterations}, seed={args.seed}, failures={len(failures)}"
    )
    for idx, f in enumerate(failures[:10], start=1):
        print(
            f"\n[{idx}] engine={f.engine} opt_dialect={f.opt_dialect}\n"
            f"  MIN : {f.minimized_sql}\n"
            f"  OPT : {f.opt_sql}\n"
            f"  ORIG: {f.orig_rows}\n"
            f"  ACT : {f.opt_rows}"
        )
    return 1 if failures else 0


if __name__ == "__main__":
    if any(arg.startswith("--") for arg in sys.argv[1:]):
        raise SystemExit(main())
    unittest.main()
