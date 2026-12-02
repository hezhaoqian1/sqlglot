import math
import sqlite3
import unittest

import duckdb

import sqlglot
from sqlglot import exp


class TestMath9eRint(unittest.TestCase):
    def test_native_and_bankers_round_dialects(self):
        for dialect in ("hive", "spark2", "spark", "databricks", ""):
            with self.subTest(native_dialect=dialect):
                self.assertEqual(
                    sqlglot.transpile("SELECT RINT(x)", read="spark", write=dialect)[0],
                    "SELECT RINT(x)",
                )

        self.assertEqual(
            sqlglot.transpile("SELECT RINT(x)", read="spark", write="duckdb")[0],
            "SELECT ROUND_EVEN(x, 0)",
        )
        self.assertEqual(
            sqlglot.transpile("SELECT RINT(x)", read="spark", write="clickhouse")[0],
            "SELECT roundBankers(x, 0)",
        )
        self.assertEqual(
            sqlglot.transpile("SELECT RINT(x)", read="spark", write="doris")[0],
            "SELECT ROUND_BANKERS(x, 0)",
        )
        # Doris HALF_EVEN_ROUND_NAME also enables ROUND(..., 'ROUND_HALF_EVEN') -> ROUND_BANKERS.
        self.assertEqual(
            sqlglot.transpile(
                "SELECT ROUND(x, 2, 'ROUND_HALF_EVEN')", read="bigquery", write="doris"
            )[0],
            "SELECT ROUND_BANKERS(x, 2)",
        )

    def test_fallback_case_dialects_and_precedence(self):
        expected_x = (
            "SELECT CASE"
            " WHEN x - FLOOR(x) < 0.5 THEN FLOOR(x)"
            " WHEN x - FLOOR(x) > 0.5 THEN FLOOR(x) + 1"
            " WHEN FLOOR(x / 2.0) * 2 = FLOOR(x) THEN FLOOR(x)"
            " ELSE FLOOR(x) + 1 END"
        )
        for dialect in (
            "sqlite",
            "postgres",
            "redshift",
            "mysql",
            "starrocks",
            "singlestore",
            "tsql",
            "fabric",
            "bigquery",
            "snowflake",
            "oracle",
            "presto",
            "trino",
            "athena",
        ):
            with self.subTest(dialect=dialect):
                self.assertEqual(
                    sqlglot.transpile("SELECT RINT(x)", read="spark", write=dialect)[0],
                    expected_x,
                )

        # Compound binary operand wraps in `(a + b) / 2.0` and `(a + b) - FLOOR(a + b)`
        # while avoiding double parens inside `FLOOR(a + b)`.
        expected_add = (
            "SELECT CASE"
            " WHEN (a + b) - FLOOR(a + b) < 0.5 THEN FLOOR(a + b)"
            " WHEN (a + b) - FLOOR(a + b) > 0.5 THEN FLOOR(a + b) + 1"
            " WHEN FLOOR((a + b) / 2.0) * 2 = FLOOR(a + b) THEN FLOOR(a + b)"
            " ELSE FLOOR(a + b) + 1 END"
        )
        for dialect in ("sqlite", "postgres", "tsql", "bigquery", "snowflake"):
            with self.subTest(compound_dialect=dialect):
                self.assertEqual(
                    sqlglot.transpile("SELECT RINT(a + b)", read="spark", write=dialect)[0],
                    expected_add,
                )

        # Malformed empty Rint AST node falls back gracefully.
        self.assertEqual(exp.Rint().sql("sqlite"), "RINT()")

    def test_copy_false_does_not_mutate_ast(self):
        exprs = (
            sqlglot.parse_one("SELECT RINT(x)", read="spark"),
            sqlglot.parse_one("SELECT RINT(a + b)", read="spark"),
            sqlglot.parse_one("SELECT RINT(1 | 2)", read="spark"),
        )
        for expr in exprs:
            before = repr(expr)
            for dialect in ("duckdb", "sqlite", "postgres", "bigquery", "doris", "spark"):
                expr.sql(dialect=dialect, copy=False)
                self.assertEqual(repr(expr), before)

    def test_live_duckdb_and_sqlite_parity(self):
        # Verify both DuckDB's native ROUND_EVEN(x, 0) and the generic SQLite/ANSI CASE
        # lowering against IEEE 754 / Java Math.rint (round-half-to-even) semantics.
        cases = (
            ("SELECT RINT(2.5)", 2.0),
            ("SELECT RINT(3.5)", 4.0),
            ("SELECT RINT(-2.5)", -2.0),
            ("SELECT RINT(-3.5)", -4.0),
            ("SELECT RINT(0.5)", 0.0),
            ("SELECT RINT(-0.5)", 0.0),
            ("SELECT RINT(2.4)", 2.0),
            ("SELECT RINT(2.6)", 3.0),
            ("SELECT RINT(-2.4)", -2.0),
            ("SELECT RINT(-2.6)", -3.0),
            ("SELECT RINT(0.0)", 0.0),
            ("SELECT RINT(5)", 5.0),
            ("SELECT RINT(-5)", -5.0),
            ("SELECT RINT(1.0 + 1.5)", 2.0),
            ("SELECT RINT(1.0 + 2.5)", 4.0),
            ("SELECT 2 * RINT(2.5)", 4.0),
            ("SELECT -RINT(3.5)", -4.0),
            ("SELECT RINT(2251799813685248.5)", 2251799813685248.0),
            ("SELECT RINT(2251799813685249.5)", 2251799813685250.0),
            ("SELECT RINT(NULL)", None),
        )
        duck_con = duckdb.connect()
        sq_con = sqlite3.connect(":memory:")
        try:
            for src_sql, expected in cases:
                with self.subTest(src_sql=src_sql):
                    duck_sql = sqlglot.transpile(src_sql, read="spark", write="duckdb")[0]
                    sq_sql = sqlglot.transpile(src_sql, read="spark", write="sqlite")[0]
                    duck_val = duck_con.execute(duck_sql).fetchone()[0]
                    sq_val = sq_con.execute(sq_sql).fetchone()[0]
                    # Also execute the generic CASE SQL directly in DuckDB to validate
                    # float/int/decimal semantics on strict SQL engines.
                    case_in_duck = duck_con.execute(sq_sql).fetchone()[0]
                    if expected is None:
                        self.assertIsNone(duck_val)
                        self.assertIsNone(sq_val)
                        self.assertIsNone(case_in_duck)
                    else:
                        self.assertEqual(float(duck_val), expected)
                        self.assertEqual(float(sq_val), expected)
                        self.assertEqual(float(case_in_duck), expected)

            # Verify special IEEE 754 float values (NaN, +Inf, -Inf) on the generic CASE SQL
            # in live DuckDB (DECIMAL/FLOAT64 compatibility).
            for literal, check in (
                ("CAST('NaN' AS DOUBLE PRECISION)", math.isnan),
                ("CAST('Infinity' AS DOUBLE PRECISION)", lambda v: math.isinf(v) and v > 0),
                ("CAST('-Infinity' AS DOUBLE PRECISION)", lambda v: math.isinf(v) and v < 0),
            ):
                with self.subTest(special=literal):
                    case_sql = sqlglot.transpile(
                        f"SELECT RINT({literal})", read="postgres", write="postgres"
                    )[0]
                    self.assertTrue(check(float(duck_con.execute(case_sql).fetchone()[0])))
        finally:
            duck_con.close()
            sq_con.close()
