from __future__ import annotations

import importlib.util
import sqlite3
import unittest

import sqlglot
from sqlglot import exp
from sqlglot.errors import ErrorLevel
from sqlglot.optimizer import optimize
from sqlglot.optimizer.annotate_types import annotate_types
from sqlglot.optimizer.qualify import qualify
from sqlglot.optimizer.simplify import simplify

_HAS_DUCKDB = importlib.util.find_spec("duckdb") is not None

SQLITE_SCHEMA: dict[str, object] = {
    "t": {"id": "INT", "label": "TEXT"},
    "t_dyn": {"id": "INT", "x": "INT"},
}

DUCKDB_SCHEMA: dict[str, object] = {
    "t_dates": {"id": "INT", "d": "DATE", "x": "INT"},
}

SQLITE_SETUP_SQL = """
CREATE TABLE t (id INT, label TEXT);
INSERT INTO t VALUES (1, 'a'), (2, '5'), (3, '0'), (4, '05'), (5, '5abc'), (6, '');
CREATE TABLE t_dyn (id INT, x INT);
INSERT INTO t_dyn VALUES (1, '5abc'), (2, 5), (3, 'a'), (4, NULL);
"""

DUCKDB_SETUP_SQL = """
CREATE TABLE t_dates (id INT, d DATE, x INT);
INSERT INTO t_dates VALUES
  (1, DATE '2024-01-01', 2),
  (2, DATE '2024-01-02', 4),
  (3, NULL, NULL);
"""


def _sort_rows(rows: list[tuple[object, ...]]) -> list[tuple[object, ...]]:
    return sorted(
        rows,
        key=lambda r: tuple((v is None, str(v) if v is not None else "") for v in r),
    )


def _run_sqlite(sql: str) -> list[tuple[object, ...]]:
    con = sqlite3.connect(":memory:")
    try:
        con.executescript(SQLITE_SETUP_SQL)
        return _sort_rows(con.execute(sql).fetchall())
    finally:
        con.close()


def _run_duckdb(sql: str) -> list[tuple[object, ...]]:
    import duckdb

    con = duckdb.connect(":memory:")
    try:
        for stmt in DUCKDB_SETUP_SQL.strip().split(";"):
            if stmt.strip():
                con.execute(stmt)
        return _sort_rows(con.execute(sql).fetchall())
    finally:
        con.close()


class TestSimplifyB4EqualityAndIsNegate(unittest.TestCase):
    """Tier 1 regressions for simplify_equality (B-4 TEXT arithmetic, exp.Is negate, DATE_ADD)."""

    def test_sqlite_text_affinity_arithmetic_not_corrupted(self) -> None:
        cases: tuple[tuple[str, list[tuple[object, ...]]], ...] = (
            ("SELECT id FROM t WHERE label + 1 = 1", [(1,), (3,), (6,)]),
            ("SELECT id FROM t WHERE label + 1 = 6", [(2,), (4,), (5,)]),
            ("SELECT id FROM t WHERE label + 1 > 5", [(2,), (4,), (5,)]),
            ("SELECT id FROM t WHERE 1 + label = 1", [(1,), (3,), (6,)]),
            ("SELECT id FROM t WHERE 5 - label = 5", [(1,), (3,), (6,)]),
            (
                "SELECT id FROM t WHERE '2' + 1 = 3",
                [(1,), (2,), (3,), (4,), (5,), (6,)],
            ),
            ("SELECT id FROM t WHERE NOT (label + 1 = 1)", [(2,), (4,), (5,)]),
            # Even INT-declared SQLite columns are dynamically typed and can store '5abc'/'a'!
            ("SELECT id FROM t_dyn WHERE x + 1 = 6", [(1,), (2,)]),
            ("SELECT id FROM t_dyn WHERE x + 1 = 1", [(3,)]),
        )

        for sql, expected in cases:
            with self.subTest(sql=sql):
                orig_ast = sqlglot.parse_one(sql, read="sqlite", error_level=ErrorLevel.RAISE)
                opt_ast = optimize(orig_ast.copy(), schema=SQLITE_SCHEMA, dialect="sqlite")
                simp_ast = simplify(
                    annotate_types(
                        qualify(orig_ast.copy(), schema=SQLITE_SCHEMA, dialect="sqlite"),
                        schema=SQLITE_SCHEMA,
                        dialect="sqlite",
                    ),
                    dialect="sqlite",
                )

                orig_rows = _run_sqlite(sql)
                opt_rows = _run_sqlite(opt_ast.sql("sqlite"))
                simp_rows = _run_sqlite(simp_ast.sql("sqlite"))

                self.assertEqual(orig_rows, expected)
                self.assertEqual(
                    opt_rows,
                    orig_rows,
                    msg=(
                        f"Full optimize diverged on SQLite!\n"
                        f"ORIG: {sql}\n"
                        f"OPT : {opt_ast.sql('sqlite')}\n"
                        f"ORIG_ROWS: {orig_rows}\n"
                        f"OPT_ROWS : {opt_rows}"
                    ),
                )
                self.assertEqual(
                    simp_rows,
                    orig_rows,
                    msg=(
                        f"Standalone simplify diverged on SQLite!\n"
                        f"ORIG: {sql}\n"
                        f"SIMP: {simp_ast.sql('sqlite')}\n"
                        f"ORIG_ROWS: {orig_rows}\n"
                        f"SIMP_ROWS: {simp_rows}"
                    ),
                )

    def test_is_negate_preserved_by_simplify_equality(self) -> None:
        # Programmatic exp.Is(..., negate=True) must NEVER have negate=True silently dropped!
        add_is_not = exp.Is(
            this=exp.Add(this=exp.column("x"), expression=exp.Literal.number(1)),
            expression=exp.Literal.number(3),
            negate=True,
        )
        res_add = simplify(add_is_not.copy())
        self.assertIsInstance(res_add, exp.Is)
        self.assertTrue(res_add.args.get("negate"))
        self.assertEqual(res_add.sql(), "x + 1 IS NOT 3")

        sub_is_not = exp.Is(
            this=exp.Sub(this=exp.Literal.number(5), expression=exp.column("x")),
            expression=exp.Literal.number(2),
            negate=True,
        )
        res_sub = simplify(sub_is_not.copy())
        self.assertIsInstance(res_sub, exp.Is)
        self.assertTrue(res_sub.args.get("negate"))
        self.assertEqual(res_sub.sql(), "5 - x IS NOT 2")

        add_is = exp.Is(
            this=exp.Add(this=exp.column("x"), expression=exp.Literal.number(1)),
            expression=exp.Literal.number(3),
        )
        res_pos = simplify(add_is.copy())
        self.assertIsInstance(res_pos, exp.Is)
        self.assertFalse(res_pos.args.get("negate"))
        self.assertEqual(res_pos.sql(), "x + 1 IS 3")

        add_is_not_null = exp.Is(
            this=exp.Add(this=exp.column("x"), expression=exp.Literal.number(1)),
            expression=exp.null(),
            negate=True,
        )
        res_null = simplify(add_is_not_null.copy())
        self.assertIsInstance(res_null, exp.Is)
        self.assertTrue(res_null.args.get("negate"))
        self.assertEqual(res_null.sql(), "x + 1 IS NOT NULL")

        pg_is_not_null = sqlglot.parse_one(
            "x + 1 IS NOT NULL", read="postgres", error_level=ErrorLevel.RAISE
        )
        res_pg = simplify(pg_is_not_null.copy(), dialect="postgres")
        self.assertIsInstance(res_pg, exp.Is)
        self.assertTrue(res_pg.args.get("negate"))
        self.assertEqual(res_pg.sql("postgres"), "x + 1 IS NOT NULL")

    def test_date_add_with_numeric_rhs_not_corrupted(self) -> None:
        expr = sqlglot.parse_one("DATE_ADD(1, INTERVAL 1 DAY) = 3", error_level=ErrorLevel.RAISE)
        res = simplify(expr.copy())
        self.assertIsInstance(res, exp.EQ)
        self.assertIsInstance(res.left, exp.DateAdd)
        self.assertEqual(res.right, exp.Literal.number(3))

    def test_positive_controls_valid_equality_simplifications_preserved(self) -> None:
        # 1. Untyped numeric equality still simplifies.
        self.assertEqual(
            simplify(sqlglot.parse_one("x + 1 = 3", error_level=ErrorLevel.RAISE)).sql(),
            "x = 2",
        )
        self.assertEqual(
            simplify(sqlglot.parse_one("5 - x < 2", error_level=ErrorLevel.RAISE)).sql(),
            "x > 3",
        )

        # 2. INT-typed column equality still simplifies cleanly on strongly-typed dialects
        # (DuckDB & Postgres) and matches live DuckDB.
        int_sql = "SELECT id FROM t_dates WHERE x + 1 = 3"
        for dialect in ("duckdb", "postgres"):
            with self.subTest(int_positive_dialect=dialect):
                opt_int = optimize(
                    sqlglot.parse_one(int_sql, read=dialect, error_level=ErrorLevel.RAISE),
                    schema=DUCKDB_SCHEMA,
                    dialect=dialect,
                )
                where_int = opt_int.find(exp.Where)
                self.assertIsNotNone(where_int)
                if where_int is not None:
                    self.assertEqual(where_int.this.sql(dialect), '"t_dates"."x" = 2')
                if dialect == "duckdb" and _HAS_DUCKDB:
                    self.assertEqual(_run_duckdb(opt_int.sql("duckdb")), [(1,)])
                    self.assertEqual(_run_duckdb(int_sql), [(1,)])

        # 3. Date + Interval equality still simplifies cleanly and matches live DuckDB.
        date_sql = "SELECT id FROM t_dates WHERE d + INTERVAL '1' DAY = DATE '2024-01-02'"
        opt_date = optimize(
            sqlglot.parse_one(date_sql, read="duckdb", error_level=ErrorLevel.RAISE),
            schema=DUCKDB_SCHEMA,
            dialect="duckdb",
        )
        self.assertIsNone(opt_date.find(exp.DateAdd))
        self.assertEqual(
            simplify(
                sqlglot.parse_one(
                    "d + INTERVAL '1' DAY = DATE '2024-01-02'",
                    error_level=ErrorLevel.RAISE,
                )
            ).sql(),
            "d = CAST('2024-01-01' AS DATE)",
        )
        if _HAS_DUCKDB:
            self.assertEqual(_run_duckdb(opt_date.sql("duckdb")), [(1,)])
            self.assertEqual(_run_duckdb(date_sql), [(1,)])


if __name__ == "__main__":
    unittest.main()
